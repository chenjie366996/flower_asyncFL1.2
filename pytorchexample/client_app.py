"""pytorchexample: 支持异步FL的客户端逻辑"""
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict, ConfigRecord
from flwr.clientapp import ClientApp

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

app = ClientApp()

@app.train()
def train(msg: Message, context: Context) -> Message:
    # 1. 解析服务端消息（全局模型和配置）
    content = msg.content
    global_model_arrays = content["arrays"]  # 服务端发送的模型参数（ArrayRecord）
    global_config = content["config"]        # 服务端配置
    alpha = global_config.get("alpha", 1.0)  # 获取alpha参数
    client_version = global_config["global_version"]  # 服务端全局版本号
    task_id = global_config.get("task_id")  # 从服务端配置中获取唯一任务ID
    if not task_id:
        print(f"客户端警告：未收到服务端的 task_id，可能影响更新匹配")
        
    # 新增：打印服务端下发的所有配置，查看是否有 learning-rate 或 lr
    print("服务端下发的配置：", dict(global_config))  
    # 新增：提取服务端下发的 lr（默认值 0.01，与原硬编码一致，保证兼容性）
    lr = global_config.get("lr", 0.01)
    # 解析服务端消息时新增
    local_epochs = global_config.get("local-epochs", 2)


    # 2. 初始化模型并加载全局参数
    model = Net()  # 模型定义
    global_params = global_model_arrays.to_torch_state_dict()  # 转换为state_dict
    model.load_state_dict(global_params)  # 加载全局参数

    # 3. 加载本地数据
    partition_id = context.node_config["partition-id"]  # 客户端数据分片ID
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config.get("batch-size", 32)
    trainloader, _ = load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha  # 传递alpha到训练数据加载
    )

    # 4. 本地训练
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loss = train_fn(
        net=model,
        trainloader=trainloader,
        epochs=local_epochs,
        lr=lr,
        device=device
    )
    num_examples = len(trainloader.dataset)  # 本地训练数据量

    # 5. 提取训练后的参数并计算增量(delta)
    trained_params = model.state_dict()
    # 计算参数增量：本地更新 - 初始全局参数
    delta_params = {
        key: trained_params[key] - global_params[key]
        for key in global_params.keys()
    }

    # 6. 构造回复内容
    trained_arrays = ArrayRecord(delta_params)  # 发送参数增量而非完整参数
    client_metrics = MetricRecord({
        "train_loss": train_loss,
        "num-examples": num_examples
    })
    client_config = ConfigRecord({
        "client_version": client_version,
        "task_id": task_id  # 回传task_id
    })

    # 7. 返回回复消息
    return Message(
        content=RecordDict({
            "arrays": trained_arrays,
            "metrics": client_metrics,
            "config": client_config
        }),
        reply_to=msg
    )

@app.evaluate()
def evaluate(msg: Message, context: Context):
    """评估逻辑保持不变"""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    alpha = msg.content["config"].get("alpha", 0.5)
    _, valloader = load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha
    )

    eval_loss, eval_acc = test_fn(model, valloader, device)
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    return Message(content=RecordDict({"metrics": metric_record}), reply_to=msg)
    