"""pytorchexample: 支持异步FL的服务器逻辑"""
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from pathlib import Path  # 新增：用于路径管理

from pytorchexample.task import Net, load_centralized_dataset, test
from pytorchexample.async_strategy import AsyncFedAvg  # 导入异步策略

# 全局指标跟踪（保持不变）
rounds = []
global_accuracies = []
global_losses = []

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """异步联邦学习主流程"""
    # 读取配置参数
    num_supernodes = context.run_config.get("num-supernodes", 10)  # 从配置获取客户端总数
    num_rounds = context.run_config["num-server-rounds"]
    fraction_evaluate = context.run_config["fraction-evaluate"]
    # 核心：读取 pyproject 中的 learning-rate，作为唯一学习率（同时用于客户端和服务端）
    unified_lr  = context.run_config["learning-rate"]
    alpha = context.run_config["alpha"]
    k = context.run_config.get("k", 5)  # 触发聚合的客户端数量
    # 读取聚合学习率的衰减系数（可选：若需保留衰减，从 pyproject 读取或设默认值）
    agg_lr_decay = context.run_config.get("agg-lr-decay", 1.00) 

      # 打印配置，验证统一学习率
    print(f"\n异步联邦配置：轮数={num_rounds}, K={k}, alpha={alpha}, "
          f"统一学习率（客户端训练+服务端聚合）={unified_lr }")

    # 初始化全局模型
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # 创建结果保存目录
    run_dir = Path("async_fl_results")
    run_dir.mkdir(exist_ok=True)

    # 初始化异步策略
    strategy = AsyncFedAvg(
        k=k,  # 聚合触发条件
        fraction_evaluate=fraction_evaluate,
        num_supernodes=num_supernodes,  # 传递客户端总数到策略
        lr=unified_lr ,  # 关键：服务端聚合学习率 = 统一学习率（learning-rate）
        lr_decay=agg_lr_decay  # 衰减系数（可选：若不需要衰减，设为 1.0）
    )
    strategy.set_save_path_and_run_dir(run_dir, str(run_dir))

    # 启动异步联邦学习
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({
            "lr": unified_lr ,
            "alpha": alpha
        }),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    # 保存最终模型
    torch.save(result.arrays.to_torch_state_dict(), run_dir / "final_model.pt")
    plot_metrics(alpha, run_dir)  # 传入保存目录

def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """全局评估逻辑（保持不变）"""
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device)

    rounds.append(server_round)
    global_accuracies.append(test_acc)
    global_losses.append(test_loss)

    print(f"第{server_round}轮全局评估：准确率={test_acc:.4f}, 损失={test_loss:.4f}")
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})

def plot_metrics(alpha: float, save_dir: Path) -> None:
    """可视化并保存指标（修改保存路径）"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(rounds, global_accuracies, marker='o', color='blue', label='全局准确率')
    plt.title(f'全局准确率 (alpha={alpha})')
    plt.xlabel('训练轮次')
    plt.ylabel('准确率')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(rounds, global_losses, marker='s', color='red', label='全局损失')
    plt.title(f'全局损失 (alpha={alpha})')
    plt.xlabel('训练轮次')
    plt.ylabel('损失值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / f'fl_metrics_alpha_{alpha}.png', dpi=300)
    print(f"可视化结果已保存至：{save_dir / f'fl_metrics_alpha_{alpha}.png'}")
    plt.close()