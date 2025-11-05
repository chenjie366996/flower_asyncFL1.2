import time
import random
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Dict, List, Tuple
from logging import INFO
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result


def worker(
    grid: Grid,
    strategy: "AsyncFedAvg",  # 传入AsyncFedAvg实例
    stop_event: threading.Event,
    task_queue: list
):
    """线程池工作线程：并行处理任务队列中的任务"""
    log(INFO, f"【工作线程 {threading.current_thread().name}】启动")
    while not stop_event.is_set():
        try:
            if task_queue:
                # 线程安全地从任务队列取任务
                with strategy.queue_lock:
                    client_id, msg = task_queue.pop(0)  # 取队首任务
                
                # 下发任务并等待回复
                #log(INFO, f"【工作线程 {threading.current_thread().name}】向客户端{client_id}发送任务（task_id={msg.content['config']['task_id']}）")
                replies = grid.send_and_receive(messages=[msg], timeout=60)  # 超时60秒
                
                # 处理客户端回复
                if replies and isinstance(replies, list):
                    with strategy.queue_lock:
                        for reply in replies:
                            strategy._process_reply(reply)
                continue
            
            # 无任务时休眠
            time.sleep(0.5)
        except Exception as e:
            log(INFO, f"【工作线程 {threading.current_thread().name}】错误: {str(e)}")
            time.sleep(1.0)
    log(INFO, f"【工作线程 {threading.current_thread().name}】已停止")


class AsyncFedAvg(FedAvg):
    def _log_strategy_start_info(
        self,
        num_rounds: int,
        initial_arrays: ArrayRecord,
        train_config: ConfigRecord,
        evaluate_config: ConfigRecord,
    ) -> None:
        log(INFO, f"          ├── 总轮数: {num_rounds}")
        log(INFO, f"          ├── 模型参数: ArrayRecord")
        log(INFO, f"          ├── 训练配置: {dict(train_config)}")
        log(INFO, f"          ├── 评估配置: {dict(evaluate_config) if evaluate_config else '空'}")
        log(INFO, "          ├── 采样策略:")
        log(INFO, f"          │       ├── 参与比例: 训练(1.0) | 评估(0.5)")
        log(INFO, f"          │       ├── 最小节点数: 训练(2) | 评估(2)")
        log(INFO, "          └── 记录键值:")
        log(INFO, "                  ├── 权重依据: 'num-examples'")
        log(INFO, "                  ├── 模型键: 'arrays'")
        log(INFO, "                  └── 配置键: 'config'")

    def __init__(self, 
                 k: int = 3, 
                 num_supernodes: int = 10, 
                 stale_threshold: int = 5, 
                 max_workers: int = 10,
                 lr: float = 0.1,  # 新增：迭代更新的学习率
                 lr_decay: float = 0.95,  # 新增：学习率衰减系数
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.k = k  # 每次聚合的最小更新数
        self.global_version = 0  # 服务器真实全局版本号
        self.pending_updates = []  # 待聚合的有效更新队列
        self.best_acc_so_far = 0.0  # 最优准确率跟踪
        self.num_supernodes = num_supernodes  # 客户端总数
        self.stale_threshold = stale_threshold  # 陈旧更新阈值
        self.save_path = None  # 模型保存路径
        self.run_dir = None  # 运行日志目录
        # 线程安全组件
        self.queue_lock = threading.Lock()  # 队列操作锁
        self.stop_event = threading.Event()  # 线程停止信号
        self.task_queue = []  # 待下发的任务队列
        # 线程池配置
        self.max_workers = max_workers  # 并行工作线程数
        self.executor = None  # 线程池实例
        # 新增：迭代更新相关参数
        self.current_arrays = None  # 当前全局模型参数（迭代基准）
        self.learning_rate = lr  # 初始学习率
        self.lr_decay = lr_decay  # 学习率衰减系数

        log(INFO, f"初始化异步策略: 陈旧阈值={stale_threshold}, 客户端总数={num_supernodes}, 并行线程数={max_workers}, 初始学习率={lr}")

    def set_save_path_and_run_dir(self, path, run_dir):
        """设置模型保存路径和运行目录"""
        self.save_path = path
        self.run_dir = run_dir

    def _process_reply(self, reply: Message):
        """处理客户端回复"""
        if not (reply.has_content() and all(k in reply.content for k in ["arrays", "metrics", "config"])):
            log(INFO, "【回复处理】回复缺少必要字段（arrays/metrics/config），跳过")
            return

        content = reply.content
        task_id = content["config"].get("task_id")
        client_base_version = content["config"].get("client_version", 0)  # 客户端基于的版本

        if not task_id:
            log(INFO, "【回复处理】回复缺少task_id，跳过")
            return

        # 使用服务器自身维护的真实全局版本
        current_global_version = self.global_version
        version_diff = current_global_version - client_base_version

        # 过滤陈旧更新
        if version_diff > self.stale_threshold:
            log(INFO, f"【回复处理】任务{task_id}（基于v{client_base_version}）版本差{version_diff}＞阈值{self.stale_threshold}，过滤")
            return

        # 存入待聚合队列（线程安全：调用方已加锁）
        self.pending_updates.append({
            "task_id": task_id,
            "params": content["arrays"],  # 此时为参数增量(delta)
            "num_examples": content["metrics"].get("num-examples", 1),
            "base_version": client_base_version,
            "metrics": content["metrics"],
            "receive_time": time.time()
        })
        log(INFO, f"【回复处理】任务{task_id}存入待聚合队列，当前队列大小: {len(self.pending_updates)}")

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> tuple[list[Message], list[str]]:
        """生成训练任务：选择客户端并创建训练消息"""
        try:
            # 获取可用客户端ID
            all_client_ids = [str(node_id) for node_id in grid.get_node_ids()]
           # log(INFO, f"【第{server_round}轮】可用客户端: {all_client_ids}")
        except Exception as e:
            log(INFO, f"【第{server_round}轮】获取客户端失败: {e}，使用默认ID")
            all_client_ids = [str(i) for i in range(self.num_supernodes)]

        if not all_client_ids:
            log(INFO, f"【第{server_round}轮】无可用客户端")
            return [], []

        # 随机选择最多5个客户端
        selected_count = min(10, len(all_client_ids))
        selected_ids = random.sample(all_client_ids, selected_count)

        # 为每个客户端创建训练任务
        task_messages = []
        for client_id_str in selected_ids:
            client_id = int(client_id_str)
            task_id = str(uuid.uuid4())  # 生成唯一任务ID
            task_config = ConfigRecord(config.copy())
            task_config["global_version"] = self.global_version  # 下发服务器真实全局版本
            task_config["task_id"] = task_id  # 附加任务ID

            # 构造训练消息（含当前全局模型参数和配置）
            msg = Message(
                content=RecordDict({"arrays": self.current_arrays, "config": task_config}),
                dst_node_id=client_id,
                message_type="train"
            )
            task_messages.append((client_id, msg))  # 存储（客户端ID+消息）元组

        #log(INFO, f"【第{server_round}轮】生成{len(task_messages)}个任务，目标客户端: {selected_ids}")
        return task_messages, selected_ids

    def _batch_send_tasks(self, tasks: List[Tuple[int, Message]]) -> None:
        """将任务批量加入队列，由线程池处理下发"""
        if not tasks:
            return
        with self.queue_lock:
            self.task_queue.extend(tasks)  # 线程安全地添加任务
        task_ids = [msg[1].content["config"]["task_id"] for msg in tasks]
        #log(INFO, f"【任务队列】新增{len(tasks)}个任务，ID: {task_ids[:3]}...（共{len(self.task_queue)}个待处理）")

    def _weighted_average(self, params_list: List[Dict], weights: List[float]) -> Dict:
        """加权平均聚合模型参数增量"""
        aggregated = {}
        for key in params_list[0].keys():
            aggregated[key] = sum(weights[i] * params_list[i][key] for i in range(len(params_list)))
        return aggregated

    def _aggregate_metrics(self, updates: List[Dict]) -> Dict:
        """聚合训练指标（如损失）"""
        total_examples = sum(u["num_examples"] for u in updates)
        if total_examples == 0:
            return {"train_loss": 0.0, "num_examples": 0}
        avg_loss = sum(u["num_examples"] * u["metrics"]["train_loss"] for u in updates) / total_examples
        return {"train_loss": avg_loss, "num_examples": total_examples}

    def _do_aggregate(self, use_count: int) -> Tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """聚合待处理队列中的有效更新，基于上一轮模型进行迭代更新"""
        with self.queue_lock:
            # 过滤陈旧更新
            valid_updates = []
            for update in self.pending_updates:
                version_diff = self.global_version - update["base_version"]
                if version_diff <= self.stale_threshold:
                    valid_updates.append(update)
                else:
                    log(INFO, f"【聚合过滤】任务{update['task_id']}（版本差{version_diff}）超过阈值，丢弃")

            # 检查是否满足聚合数量
            if len(valid_updates) < use_count:
                log(INFO, f"【聚合条件不足】有效更新{len(valid_updates)}＜需聚合数量{use_count}，跳过")
                self.pending_updates = valid_updates  # 保留有效更新
                return None, None

            # 取出前use_count个更新用于聚合，剩余保留
            updates_to_use = valid_updates[:use_count]
            self.pending_updates = valid_updates[use_count:]  # 已聚合更新出队

        # 计算聚合权重（数据量占比 × 陈旧度惩罚）
        total_examples = sum(u["num_examples"] for u in updates_to_use)
        weights = []
        for u in updates_to_use:
            data_ratio = u["num_examples"] / total_examples  # 数据量占比
            staleness = self.global_version - u["base_version"]  # 基于真实版本计算陈旧度
            weights.append(data_ratio * (1.0 / (1.0 + staleness)))  # 权重公式

        # 执行模型参数增量聚合
        try:
            # 此时params_list是参数增量(delta)的列表
            params_list = [u["params"].to_torch_state_dict() for u in updates_to_use]
            aggregated_delta = self._weighted_average(params_list, weights)
        except Exception as e:
            log(INFO, f"【参数增量聚合失败】{e}")
            return None, None

        # 核心改动：基于上一轮全局模型迭代更新（类似SGD）
        try:
            # 获取上一轮全局模型参数
            old_global_params = self.current_arrays.to_torch_state_dict()
            # 迭代更新：新参数 = 旧参数 + 学习率 * 聚合后的delta
            new_global_params = {
                key: old_global_params[key] + self.learning_rate * aggregated_delta[key]
                for key in old_global_params.keys()
            }
            aggregated_arrays = ArrayRecord(new_global_params)
        except Exception as e:
            log(INFO, f"【全局模型迭代更新失败】{e}")
            return None, None

        # 聚合指标并更新全局版本
        agg_metrics = self._aggregate_metrics(updates_to_use)
        self.global_version += 1  # 聚合完成后，真实全局版本号+1
        self.current_arrays = aggregated_arrays  # 更新当前全局模型为新模型
        
        # 学习率衰减
        self.learning_rate *= self.lr_decay
        log(INFO, f"【迭代聚合完成】使用{len(updates_to_use)}个更新，全局版本升级至v{self.global_version}，当前学习率: {self.learning_rate:.4f}")

        return aggregated_arrays, MetricRecord(agg_metrics)

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[Callable[[int, ArrayRecord], Optional[MetricRecord]]] = None,
    ) -> Result:
        """启动异步联邦学习主流程"""
        log(INFO, "\n===== 启动异步联邦学习 =====")
        self._log_strategy_start_info(num_rounds, initial_arrays, train_config, evaluate_config)
        self.summary()

        # 初始化配置
        train_config = ConfigRecord() if not train_config else train_config
        evaluate_config = ConfigRecord() if not evaluate_config else evaluate_config
        result = Result()
        t_start = time.time()
        self.current_arrays = initial_arrays  # 初始化当前全局模型

        # 启动线程池
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        for _ in range(self.max_workers):
            self.executor.submit(
                worker,
                grid=grid,
                strategy=self,
                stop_event=self.stop_event,
                task_queue=self.task_queue
            )

        # 初始评估
        if evaluate_fn:
            initial_eval = evaluate_fn(0, initial_arrays)
            if initial_eval:
                log(INFO, f"【初始评估】准确率={initial_eval.get('accuracy', 0):.4f}, 损失={initial_eval.get('loss', 0):.4f}")
                result.evaluate_metrics_serverapp[0] = initial_eval

        # 主循环：按轮次生成任务并聚合
        for current_round in range(1, num_rounds + 1):
            log(INFO, f"\n===== 【第{current_round}/{num_rounds}轮】 =====")
            
            # 1. 生成并下发训练任务
            train_tasks, selected_ids = self.configure_train(
                current_round, self.current_arrays, train_config, grid
            )
            self._batch_send_tasks(train_tasks)  # 任务加入队列

            # 2. 确定本轮聚合所需的更新数量
            current_M = 10
            log(INFO, f"【聚合配置】计划聚合{current_M}个更新，当前待聚合队列大小: {len(self.pending_updates)}")

            # 3. 等待足够的有效更新
            while not self.stop_event.is_set():
                with self.queue_lock:
                    # 统计有效更新数量
                    valid_count = 0
                    for update in self.pending_updates:
                        if self.global_version - update["base_version"] <= self.stale_threshold:
                            valid_count += 1
                    if valid_count >= current_M:
                        break  # 满足条件，退出等待
                # 不满足条件时休眠
                #log(INFO, f"【等待更新】当前有效更新{valid_count}＜{current_M}，休眠1秒...")
                time.sleep(1.0)

            # 4. 执行聚合（若满足条件）
            aggregated_arrays, agg_metrics = self._do_aggregate(current_M)
            if aggregated_arrays:
                result.arrays = aggregated_arrays
                if agg_metrics:
                    result.train_metrics_clientapp[current_round] = agg_metrics
                    log(INFO, f"【本轮指标】平均训练损失={agg_metrics.get('train_loss', 0):.4f}")

            # 5. 全局模型评估
            if evaluate_fn:
                eval_result = evaluate_fn(current_round, self.current_arrays)
                if eval_result:
                    log(INFO, f"【全局评估】准确率={eval_result.get('accuracy', 0):.4f}, 损失={eval_result.get('loss', 0):.4f}")
                    result.evaluate_metrics_serverapp[current_round] = eval_result

        # 终止流程
        self.stop_event.set()
        self.executor.shutdown(wait=True, cancel_futures=False)
        log(INFO, "所有工作线程已正常关闭")

        # 输出最终信息
        log(INFO, f"\n===== 异步联邦学习完成 =====")
        log(INFO, f"总耗时: {time.time() - t_start:.2f}秒")
        log(INFO, f"最终全局模型版本: v{self.global_version}")
        return result
    