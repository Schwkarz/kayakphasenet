#!/usr/bin/env python3
"""E0：多数类与轻量 Raw-IMU TCN/CNN 基线。

脚本一次训练一个按运动员隔离的 fold。输入 manifest 中的每条 session
必须指向 align_video_imu.py 生成的 aligned_imu_phase.npz。

重要边界：
1. phase_id=0 是 unknown，只做 loss mask，不是第五类。
2. 不跨 session 拼接窗口，避免将停顿或两段记录首尾连接。
3. 归一化统计量、类别权重只由训练运动员计算。
4. 默认拒绝尚未 approved 或未完成 event_calibrated 同步的数据。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset


# ============================================================================
# 全局常量定义
# ============================================================================

# 用于标注无效或待标注的样本，这些样本在计算loss时被忽略
# CrossEntropyLoss中的ignore_index参数会跳过这些标记的梯度计算
IGNORE_INDEX = -100

# 四个皮划艇划水阶段的名称
# 分别对应phase_id的1,2,3,4值（0是unknown，不计入分类）
PHASE_NAMES = ["entry_catch", "pull_drive", "exit_release", "recovery"]


# ============================================================================
# 数据类定义
# ============================================================================

@dataclass(frozen=True)
class SessionSpec:
    """一次训练session的元数据规范。
    
    这个数据类表示从manifest中读取的每条session记录，包含了数据
    的来源、验证状态和完整性校验信息。frozen=True确保对象不可变。
    """
    athlete_id: str              # 运动员唯一标识符
    session_id: str              # session唯一标识符
    aligned_npz: str             # align_video_imu.py生成的对齐数据文件的绝对路径
    annotation_status: str       # 标注状态，必须="approved"才能用于正式训练
    annotation_revision: str     # 标注版本号，用于追踪修改历史
    sync_status: str             # 同步校准状态，必须="event_calibrated"表示已完成视频-IMU时间同步
    sync_version: str            # 同步算法版本号
    aligned_npz_sha256: str      # NPZ文件的SHA-256校验和，用于验证数据完整性和防止篡改


@dataclass
class WindowRecord:
    """一个时间窗口及其完整的溯源信息。
    
    用于存储从session中提取的滑动窗口数据及其元数据，保留来源字段
    便于在模型预测结果中追踪每个预测的来源（哪个运动员、哪个session、哪个时刻）。
    """
    x: np.ndarray               # IMU数据窗口，shape=[6, window_samples]，6个通道已转置
    y: np.ndarray               # 标签窗口，shape=[window_samples]，值为0-3（代表4个阶段）或-100（IGNORE_INDEX）
    athlete_id: str             # 此窗口来自的运动员ID
    session_id: str             # 此窗口来自的session ID
    start_sample: int           # 窗口在原始session中的起始样本索引（用于回溯原始时刻）


def parse_args() -> argparse.Namespace:
    """解析命令行参数并返回参数对象。
    
    Returns:
        argparse.Namespace: 包含所有参数的对象，属性名对应参数名（下划线替代连字符）
    """
    parser = argparse.ArgumentParser(description=__doc__)
    
    # ===================== 数据和文件参数 =====================
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Manifest JSON文件的路径，包含所有session的元数据")
    parser.add_argument("--test-athlete", required=True,
                        help="用作测试集的运动员ID（完全隔离，不参与训练）")
    parser.add_argument("--val-athlete", required=True,
                        help="用作验证集的运动员ID（完全隔离）")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="输出目录，保存模型、统计量、预测结果等")
    
    # ===================== 数据处理参数 =====================
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子，确保可复现性")
    parser.add_argument("--sample-rate", type=int, default=100,
                        help="IMU采样率（Hz），用于计算窗口大小")
    parser.add_argument("--window-seconds", type=float, default=4.0,
                        help="时间窗口大小（秒），default=4.0意为400个样本")
    parser.add_argument("--train-stride-seconds", type=float, default=2.0,
                        help="训练集窗口滑动步长（秒），default=2.0产生50%%重叠")
    parser.add_argument("--eval-stride-seconds", type=float, default=4.0,
                        help="验证/测试集窗口步长（秒），default=4.0表示不重叠")
    parser.add_argument("--min-valid-fraction", type=float, default=0.95,
                        help="窗口保留阈值，有效标注样本占比必须≥此值，否则丢弃")
    
    # ===================== 训练超参数 =====================
    parser.add_argument("--batch-size", type=int, default=16,
                        help="单个batch的窗口数量")
    parser.add_argument("--epochs", type=int, default=80,
                        help="最大训练轮数")
    parser.add_argument("--patience", type=int, default=12,
                        help="Early stopping耐心值，验证F1无改进的轮数超过此值则停止")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="AdamW优化器初始学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="L2正则化系数（AdamW的weight_decay）")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader加载数据的进程数，0表示主进程加载")
    parser.add_argument("--device", default="cuda",
                        help="计算设备，'cuda'表示GPU，'cpu'表示CPU")
    
    # ===================== 调试和验证参数 =====================
    parser.add_argument(
        "--allow-unready-data",
        action="store_true",
        help="仅供接口调试：允许使用未approved或未event_calibrated的数据；结果会标记non_formal",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="试运行模式：只检查manifest、数据和划分，不创建模型、不训练、不输出结果",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """设置所有随机数生成器的种子，确保实验可复现。
    
    Args:
        seed: 随机种子值
        
    注意：这只能保证同一硬件上的结果可复现；不同GPU或CUDA版本可能有微小差异。
    """
    random.seed(seed)              # Python原生random模块
    np.random.seed(seed)           # NumPy随机数生成器
    torch.manual_seed(seed)        # PyTorch CPU随机数生成器
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # PyTorch所有GPU的随机数生成器


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path, allow_unready: bool) -> tuple[str, list[SessionSpec]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = str(payload.get("dataset_version", ""))
    if not version:
        raise ValueError("manifest 缺少 dataset_version")
    raw_sessions = payload.get("sessions")
    if not isinstance(raw_sessions, list) or not raw_sessions:
        raise ValueError("manifest.sessions 必须是非空数组")

    required = set(SessionSpec.__dataclass_fields__)
    sessions: list[SessionSpec] = []
    for index, row in enumerate(raw_sessions):
        missing = required - set(row)
        if missing:
            raise ValueError(f"sessions[{index}] 缺少字段: {sorted(missing)}")
        spec = SessionSpec(**{key: str(row[key]) for key in required})
        data_path = Path(spec.aligned_npz)
        if not data_path.is_absolute() or not data_path.is_file():
            raise FileNotFoundError(f"aligned_npz 必须是存在的绝对路径: {data_path}")
        if not allow_unready:
            if spec.annotation_status != "approved":
                raise ValueError(f"{spec.session_id}: annotation_status 不是 approved")
            if spec.sync_status != "event_calibrated":
                raise ValueError(f"{spec.session_id}: sync_status 不是 event_calibrated")
            if not spec.aligned_npz_sha256 or spec.aligned_npz_sha256 == "replace_me":
                raise ValueError(f"{spec.session_id}: aligned_npz_sha256 未冻结")
            actual = file_sha256(data_path)
            if actual != spec.aligned_npz_sha256:
                raise ValueError(f"{spec.session_id}: NPZ SHA-256 与 manifest 不一致")
        sessions.append(spec)
    return version, sessions


def split_sessions(
    sessions: list[SessionSpec], test_athlete: str, val_athlete: str
) -> dict[str, list[SessionSpec]]:
    """按运动员ID分割session数据集。
    
    划分方案：完全按运动员隔离，确保不同人fold间没有数据泊漏。
    - Train: 除test、val外的所有运动员的sessions（一个或多个）
    - Val: val_athlete的所有sessions
    - Test: test_athlete的所有sessions
    
    Args:
        sessions: SessionSpec列表
        test_athlete: 测试运动员ID（字符串）
        val_athlete: 验证运动员ID（字符串）
        
    Returns:
        {"train": [...], "val": [...], "test": [...]}
        
    Raises:
        ValueError: 运动员不存在或train集为空时
    """
    if test_athlete == val_athlete:
        raise ValueError("test-athlete 与 val-athlete 不能相同")
    athlete_ids = {item.athlete_id for item in sessions}
    missing = {test_athlete, val_athlete} - athlete_ids
    if missing:
        raise ValueError(f"manifest 中不存在运动员: {sorted(missing)}")
    
    # 按运动员分类
    result = {"train": [], "val": [], "test": []}
    for item in sessions:
        # 根据运动员ID判实起属于哪个role
        role = (
            "test"
            if item.athlete_id == test_athlete
            else "val"
            if item.athlete_id == val_athlete
            else "train"
        )
        result[role].append(item)
    
    # 检验训练集不为空
    if not result["train"]:
        raise ValueError("训练运动员为空—至少需要三名运动员才能形成 train/val/test")
    return result


def load_aligned_session(spec: SessionSpec) -> tuple[np.ndarray, np.ndarray]:
    """从已对齐的NPZ文件中加载IMU数据和策书日志标注。
    
    NPZ文件结构（由align_video_imu.py生成）：
    - imu: shape=[N, 6]，6通道=3轴加速度+3轴角速度
    - phase_id: shape=[N]，值限制为0-4：0=unknown、1-4=实际上了负载的四个阶段
    - valid_supervision: shape=[N]，布尔数组，True表示此样本有有效标注
    
    Args:
        spec: SessionSpec对象
        
    Returns:
        (imu, target)
        - imu: [N, 6]的float32数组
        - target: [N]的int64数组，值为-100（丢弃）或0-3（四类之一）
        
    Raises:
        ValueError: 数据维度不整或包含NaN/Inf值
    """
    with np.load(spec.aligned_npz, allow_pickle=False) as data:
        # 检查整个必需字段
        required = {"imu", "phase_id", "valid_supervision"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{spec.session_id}: NPZ 缺少 {sorted(missing)}")
        
        # 加载数据並转换类型
        imu = np.asarray(data["imu"], dtype=np.float32)
        phase_id = np.asarray(data["phase_id"], dtype=np.int64)
        valid = np.asarray(data["valid_supervision"], dtype=bool)

    # 数据完整性检验
    if imu.ndim != 2 or imu.shape[1] != 6:
        raise ValueError(f"{spec.session_id}: imu 应为 [N,6]，实际 {imu.shape}")
    if len(imu) != len(phase_id) or len(imu) != len(valid):
        raise ValueError(f"{spec.session_id}: imu/phase_id/valid_supervision 长度不一致")
    if not np.isfinite(imu).all():
        raise ValueError(f"{spec.session_id}: IMU 含 NaN/Inf")

    # 标注齐次策略：phase_id=0是unknown，用-100標記为丢弃样本
    # phase_id=1-4转换为0-3的真实标签
    target = np.full(len(phase_id), IGNORE_INDEX, dtype=np.int64)
    supervised = valid & (phase_id >= 1) & (phase_id <= 4)  # 有效且不是unknown
    target[supervised] = phase_id[supervised] - 1  # phase_id 1-4 -> 0-3
    return imu, target


def build_windows(
    specs: Iterable[SessionSpec],
    window_samples: int,
    stride_samples: int,
    min_valid_fraction: float,
) -> list[WindowRecord]:
    """从 session 中提取固定长度的滑动时间窗口。
    
    滑动窗口技术：根据 stride_samples 滑动，漐取重叠筋ぎ畳速窗口。
    - 过滤有效标注比例低于阈值的窗口。
    - **重要：不跨session拼橙窗口。**
    
    Args:
        specs: SessionSpec迭代器
        window_samples: 每个窗口的样本数
        stride_samples: 窗口滑动步敷
        min_valid_fraction: 窗口保留阈值
        
    Returns:
        WindowRecord对象列表
    """
    records: list[WindowRecord] = []
    for spec in specs:
        imu, target = load_aligned_session(spec)
        for start in range(0, len(imu) - window_samples + 1, stride_samples):
            stop = start + window_samples
            y = target[start:stop]
            valid_fraction = float(np.mean(y != IGNORE_INDEX))
            if valid_fraction < min_valid_fraction:
                continue
            records.append(
                WindowRecord(
                    x=imu[start:stop].T.copy(),
                    y=y.copy(),
                    athlete_id=spec.athlete_id,
                    session_id=spec.session_id,
                    start_sample=start,
                )
            )
    return records


def channel_statistics(specs: Iterable[SessionSpec]) -> tuple[np.ndarray, np.ndarray]:
    """仅从训练session计算各个IMU通道的均值和标准差。
    
    重要：厪使用训练运动员的数据计算统计量，以防止流水。
    
    Args:
        specs: 训练session的迭代器
        
    Returns:
        (channel_mean, channel_std): 各通道的均值和标准差
    """
    count = 0
    total = np.zeros(6, dtype=np.float64)
    total_sq = np.zeros(6, dtype=np.float64)
    for spec in specs:
        imu, _ = load_aligned_session(spec)
        count += len(imu)
        total += imu.sum(axis=0, dtype=np.float64)
        total_sq += np.square(imu, dtype=np.float64).sum(axis=0)
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 1e-12)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


class WindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """滑动窗口PyTorch数据集（支持正与化和数据上基氢闡）。"""
    
    def __init__(
        self,
        records: list[WindowRecord],
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool,
    ) -> None:
        """初始化数据集。
        
        Args:
            records: WindowRecord对象列表
            mean: [6]个通道的均值
            std: [6]个通道的标准差
            augment: 是否进行数据上基氢闡（一般仅train=True）
        """
        self.records = records
        # 为了效率，夷次护板化统计量为[C,1]形状，含便广播
        self.mean = torch.from_numpy(mean[:, None])
        self.std = torch.from_numpy(std[:, None])
        self.augment = augment

    def __len__(self) -> int:
        """\u8fd4\u56de\u6570\u636e\u96c6\u5927\u5c0f"""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """从索引加载一个窗口。
        
        Args:
            index: 窗口索引
            
        Returns:
            (x, y, record_index)
            - x: [6, window_samples]正与化的IMU数据
            - y: [window_samples]的标签
            - record_index: 此窗口在records中的索引（用于回溯）
        """
        record = self.records[index]
        # 正与化: (x - mean) / std
        x = (torch.from_numpy(record.x) - self.mean) / self.std
        
        if self.augment:
            # 数据上基氢闡：乐趣氢闡不做3D旋转以保持重力/佐戴方向语义
            scale = 1.0 + 0.03 * torch.randn(6, 1)  # 上基氢闡庅厨+3%
            x = x * scale + 0.01 * torch.randn_like(x)  # 高斯噪声（半基氢闡0.01）
        
        return x.float(), torch.from_numpy(record.y), index


class ResidualTemporalBlock(nn.Module):
    """目标是一个残差时间卷积块。
    
    特性：
    - **空洞卷积** (是造橙或上提启变)：padding=2*dilation保持时间长度不变
    - **GroupNorm：** 改了了靠轮软，对小Batch友好
    - **残差连接：** 会偏水保策略（x + net(x)）
    - **布尔护板：** 0.1比例的drop-out
    
    Args:
        channels: 输入重次物幹道数
        dilation: 空洞比例（指数颅裡梯度推氏）
        dropout: dropout比例
    """
    
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1) -> None:
        super().__init__()
        # 为了kernel=5时保持时间长度不变，需要padding=2*dilation
        padding = 2 * dilation
        self.net = nn.Sequential(
            # 第一个空洞卷积
            nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation),
            nn.GroupNorm(8, channels),  # 8组组靠轮轫
            nn.GELU(),                  # 高斯阔值
            nn.Dropout(dropout),
            # 第二个空洞卷积
            nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传难
        
        Args:
            x: [B, C, T] 形状
            
        Returns:
            应阙: [B, C, T]，与输入相同形状
        """
        # 残差退出: GELU(x + net(x))
        return self.activation(x + self.net(x))


class RawImuTCN(nn.Module):
    """简介：输入IMU原始6通道数据，逐时间点上每一个时水次预测其会俄速馬。
    
    模型结构：
    1. 输入橙领域: Conv1d(6 -> 64) 及 GroupNorm + GELU
    2. 个时间网络块: 4个 ResidualTemporalBlock
       - 第1个: dilation=1，感受野=9
       - 第2个: dilation=2，感受野=17
       - 第3个: dilation=4，感受野=33
       - 第4个: dilation=8，感受野=65  <- 可以覆盖整个4秒窗口
    3. 输出头: Conv1d(64 -> 4)，逐点分类
    
    参数数：约169k
    
    优势：输入重量住，橙起橙和粗鲁非事义
    """

    def __init__(self) -> None:
        super().__init__()
        # 输入橙领域: 6倚道 -> 64通道特征探测
        self.input_projection = nn.Sequential(
            nn.Conv1d(6, 64, kernel_size=7, padding=3),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        # 个时间网络块，空洞逗鼬上惏
        self.blocks = nn.Sequential(
            ResidualTemporalBlock(64, 1),  # 便一次旋转
            ResidualTemporalBlock(64, 2),  # 两次旋转
            ResidualTemporalBlock(64, 4),  # 四次旋转
            ResidualTemporalBlock(64, 8),  # 八次旋转
        )
        # 输出头: 逐点五校平详（不改时间维度）
        self.head = nn.Conv1d(64, 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传难
        
        Args:
            x: [B, 6, T] 形状，B=batch数，6=IMU通道数，T=时序长度
            
        Returns:
            logits: [B, 4, T]，丢个时间点的基校分数
        """
        return self.head(self.blocks(self.input_projection(x)))


def class_weights(records: list[WindowRecord]) -> tuple[np.ndarray, np.ndarray]:
    """计算类别平衡权重以帮助不平衡隆织。
    
    撩普：少数类次出现强过多数类次时，空瓣一个类别次數加断旨
    权重扇逻：次數吹特性 = 总样本数 / (4 * 次數碩栆)
    
    Args:
        records: 训练集窗口
        
    Returns:
        (class_counts, class_weights)
        - class_counts: [4] 形的整数数组，每类的样本数
        - class_weights: [4] 形的float32一情桥，每类的权重
        
    Raises:
        ValueError: 次數次數配不上一个类别时
    """
    # 合并所有窗口的会起注联井批批重，删除IGNORE_INDEX样本
    labels = np.concatenate([item.y[item.y != IGNORE_INDEX] for item in records])
    # 数上每逢类次样本数
    counts = np.bincount(labels, minlength=4).astype(np.float64)
    
    # 检验是否上边感遗離单个类
    if np.any(counts == 0):
        raise ValueError(f"训练折卙丢了一些相位，第次數數提供={counts.astype(int).tolist()}")
    
    # 权重 = 总样本数 / (4 * 第次數數)，然之后正与化
    weights = counts.sum() / (4.0 * counts)
    weights /= weights.mean()  # 正与化：使权重着平均简体为1
    return counts.astype(np.int64), weights.astype(np.float32)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """计算精简記醨缺失揃相平衡分类结果。
    
    逐序指新：
    - sample_count: 采样数量
    - accuracy: 整体准确率
    - balanced_accuracy: 平衡准确率（各类不管是否不平衡）
    - macro_f1: 宏漐候的F1（不想橙残缺失、收回率事简伈核値後，彎基串手推莁）
    - weighted_f1: 加权平晶批F1（根据每类样本數加权）
    - per_class: 每类的precision, recall, f1, support
    - confusion_matrix: 不会稻画
    
    Args:
        y_true: 真实标签，[N] 形
        y_pred: 上轉歨贝，[N] 形
        
    Returns:
        包含所有指业的字典
    """
    # sklearn.metrics.precision_recall_fscore_support 辅計每类的粿绪、回召、F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(4), zero_division=0
    )
    return {
        "sample_count": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        # 每个类的指业
        "per_class": {
            PHASE_NAMES[i]: {
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": support[i],
            }
            for i in range(4)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(4)),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
    """连续评估模律性能及基校分埸。
    
    特性：
    - 不进行反向水流（使用torch.no_grad())
    - 辅計上指觯（粗及所有童記等）
    - 只俗存有效标签的样本（理騈mask晒出）
    - 較年窗口索引（用于反向推捲源）
    
    Args:
        model: 训练完稥的网络模律
        loader: 棍黎輯橙冶（验证/测试）
        device: 计算设备
        criterion: loss冶模。通常暨为CrossEntropyLoss，redction='sum'
        
    Returns:
        (metrics, y_true, y_pred, source_index, avg_loss)
        - metrics: 详细的分类指业字典
        - y_true: 真实标签，[N]
        - y_pred: 预测标签，[N]
        - source_index: 每个推端样本地序号ン窗口中的索引
        - avg_loss: 平均loss
    """
    model.eval()  # 轻化模式（抷烫不优化）
    
    # 累贄对子包再起款输出
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    record_indices: list[np.ndarray] = []  # 窗口源索引
    loss_sum = 0.0
    valid_count = 0
    
    with torch.inference_mode():  # 第一段提估：水流不赧钸专措、暨核计算关關譯结果
        for x, y, indices in loader:
            x, y = x.to(device), y.to(device)
            
            # 前向传难，获取策书日志logits: [B, 4, T]
            logits = model(x)
            
            # 辅記loss（只計有效样本）
            loss_sum += float(criterion(logits, y).item())
            
            # 朓割有效标签（理騈mask）
            mask = y != IGNORE_INDEX
            valid_count += int(mask.sum().item())
            
            # 取最大logit作为上轉歨贝
            pred = logits.argmax(dim=1)
            
            # 保管不包含有效基校縐的席位
            truths.append(y[mask].cpu().numpy())
            predictions.append(pred[mask].cpu().numpy())
            
            # 輅保窗口源索引（每个推端样本旦在哪个窗口）
            # eval窗口固定400点（4s * 100Hz）
            expanded = indices[:, None].expand_as(y)  # 八一个index变成[B,T]形
            record_indices.append(expanded[mask.cpu()].numpy())
    
    # 合端所有batch的结果
    y_true = np.concatenate(truths)
    y_pred = np.concatenate(predictions)
    source_index = np.concatenate(record_indices)
    
    return (
        classification_metrics(y_true, y_pred),
        y_true,
        y_pred,
        source_index,
        loss_sum / max(valid_count, 1),  # 辅記上平均loss
    )


def ensure_output_dir(path: Path, dry_run: bool) -> None:
    """确保输出目录存在且为空，防止残留输出。
    
    Args:
        path: 输出目录路径
        dry_run: 是否为试运行，为True时不执行
    
    Raises:
        FileExistsError: 目录存在且非空时
    """
    if dry_run:
        return
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空结果目录: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    """主训练流程。
    
    工作流：
    1. 解析命令行参数
    2. 加载manifest和session元数据
    3. 按运动员分割train/val/test
    4. 从各session中构造滑动窗口
    5. 计算训练集统计量（仅用于正常化）
    6. 计算类别权重（处理类别不平衡）
    7. 创建PyTorch数据集和DataLoader
    8. 初始化模型、优化器、损失函数
    9. 训练循环（含Early Stopping）
    10. 在测试集上评估
    11. 保存模型checkpoint、统计量、预测结果
    
    Returns:
        int: 返回码（0表示成功）
    """
    args = parse_args()
    set_seed(args.seed)
    if not (0.0 < args.min_valid_fraction <= 1.0):
        raise ValueError("min-valid-fraction 必须在 (0,1] 内")

    # 步骤1-3: 数据加载与划分
    dataset_version, sessions = load_manifest(args.manifest, args.allow_unready_data)
    split = split_sessions(sessions, args.test_athlete, args.val_athlete)
    
    # 步骤4: 窗口提取
    window_samples = round(args.window_seconds * args.sample_rate)
    train_stride = round(args.train_stride_seconds * args.sample_rate)
    eval_stride = round(args.eval_stride_seconds * args.sample_rate)
    records = {
        "train": build_windows(
            split["train"], window_samples, train_stride, args.min_valid_fraction
        ),
        "val": build_windows(
            split["val"], window_samples, eval_stride, args.min_valid_fraction
        ),
        "test": build_windows(
            split["test"], window_samples, eval_stride, args.min_valid_fraction
        ),
    }
    for role, rows in records.items():
        if not rows:
            raise ValueError(f"{role} 没有满足有效标签比例的窗口")

    # 生成数据划分总结（包括运动员、session、窗口数）
    split_summary = {
        "dataset_version": dataset_version,
        "formal_protocol": not args.allow_unready_data,
        "roles": {
            role: {
                "athletes": sorted({x.athlete_id for x in specs}),
                "sessions": [asdict(x) for x in specs],
                "window_count": len(records[role]),
            }
            for role, specs in split.items()
        },
        "window_samples": window_samples,
        "train_stride_samples": train_stride,
        "eval_stride_samples": eval_stride,
        "min_valid_fraction": args.min_valid_fraction,
    }
    print(json.dumps(json_ready(split_summary), ensure_ascii=False, indent=2))
    
    # 试运行模式：只检查不训练
    if args.dry_run:
        print("DRY RUN PASS：未创建模型、未训练、未写结果。")
        return 0

    # 步骤5-6: 统计量和类别权重
    ensure_output_dir(args.output_dir, dry_run=False)
    write_json(args.output_dir / "split_manifest.json", split_summary)
    write_json(args.output_dir / "arguments.json", vars(args))

    mean, std = channel_statistics(split["train"])
    counts, weights = class_weights(records["train"])
    np.savez_compressed(
        args.output_dir / "train_statistics.npz",
        channel_mean=mean,
        channel_std=std,
        class_counts=counts,
        class_weights=weights,
    )

    # 步骤7: 创建数据集和加载器
    datasets = {
        role: WindowDataset(rows, mean, std, augment=(role == "train"))
        for role, rows in records.items()
    }
    loaders = {
        role: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(role == "train"),
            num_workers=args.num_workers,
            pin_memory=args.device.startswith("cuda"),
        )
        for role, dataset in datasets.items()
    }

    # 步骤8: 模型和优化器初始化
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但 taac 环境检测不到 CUDA")
    device = torch.device(args.device)
    model = RawImuTCN().to(device)
    
    # 损失函数：带类别权重处理不平衡
    criterion_train = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device), ignore_index=IGNORE_INDEX
    )
    # 评估时使用reduction='sum'便于平均化
    criterion_sum = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")
    
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 步骤9: 训练循环
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_val_f1 = -1.0
    best_epoch = 0
    stale = 0
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        
        # 每个epoch遍历训练batch
        for x, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion_train(model(x), y)  # 前向+损失计算
            loss.backward()                       # 反向传播
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # 梯度裁剪
            optimizer.step()                      # 参数更新
            train_loss += float(loss.item())
            batches += 1
        
        scheduler.step()  # 学习率衰减
        
        # 每个epoch在验证集上评估
        val_metrics, _, _, _, val_loss = evaluate(
            model, loaders["val"], device, criterion_sum
        )
        
        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(batches, 1),
            "val_loss": val_loss,
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(json_ready(row), ensure_ascii=False))
        
        # Early Stopping: 基于验证F1
        if row["val_macro_f1"] > best_val_f1 + 1e-6:
            best_val_f1 = float(row["val_macro_f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())  # 保存最佳参数
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"触发Early Stopping（耐心={args.patience}）")
                break

    # 步骤10: 在测试集上评估
    if best_state is None:
        raise RuntimeError("训练未生成最佳 checkpoint")
    model.load_state_dict(best_state)  # 加载最佳参数
    test_metrics, y_true, y_pred, window_index, test_loss = evaluate(
        model, loaders["test"], device, criterion_sum
    )

    # 作为baseline的多数类分类器
    train_labels = np.concatenate(
        [item.y[item.y != IGNORE_INDEX] for item in records["train"]]
    )
    majority_class = int(np.bincount(train_labels, minlength=4).argmax())
    majority_pred = np.full_like(y_true, majority_class)
    majority_metrics = classification_metrics(y_true, majority_pred)

    # 步骤11: 保存结果
    torch.save(
        {
            "model_state": best_state,
            "model_name": "RawImuTCN",
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
            "channel_mean": mean,
            "channel_std": std,
            "phase_names": PHASE_NAMES,
        },
        args.output_dir / "e0_tcn_best.pt",
    )
    write_json(args.output_dir / "training_history.json", {"history": history})
    write_json(
        args.output_dir / "metrics.json",
        {
            "formal_protocol": not args.allow_unready_data,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
            "test_loss": test_loss,
            "majority_class": majority_class,
            "models": {"majority": majority_metrics, "raw_imu_tcn": test_metrics},
        },
    )
    np.savez_compressed(
        args.output_dir / "test_predictions.npz",
        y_true=y_true,
        majority_pred=majority_pred,
        tcn_pred=y_pred,
        test_window_index=window_index,
    )
    print(f"E0 完成，结果目录：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
