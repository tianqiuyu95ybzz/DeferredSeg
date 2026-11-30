# -*- coding: utf-8 -*-
"""
训练图像编码器和掩膜解码器
冻结提示图像编码器
"""

# %% 设置环境
import numpy as np  # 导入NumPy库
import matplotlib.pyplot as plt  # 导入绘图库
import os  # 导入操作系统功能
import cv2
join = os.path.join  # 简化路径连接的写法
from tqdm import tqdm  # 导入进度条库
from skimage import transform  # 导入图像处理库
import torch  # 导入PyTorch库
import torch.nn as nn  # 导入PyTorch神经网络模块
from torch.utils.data import Dataset, DataLoader  # 导入数据集和数据加载器
import monai  # 导入MONAI库，用于医疗成像
from segment_anything import sam_model_registry  # 导入SAM模型注册表
import torch.nn.functional as F  # 导入功能性模块
import argparse  # 导入参数解析模块
import random  # 导入随机数模块
from datetime import datetime  # 导入日期时间模块
import shutil  # 导入文件操作模块
import glob  # 导入文件路径操作模块

# 设置随机种子
torch.manual_seed(2025)  # 设置CPU随机种子
torch.cuda.empty_cache()  # 清空CUDA缓存
input_size = 1024
# torch.distributed.init_process_group(backend="gloo")  # 初始化分布式进程组（注释掉）

os.environ["OMP_NUM_THREADS"] = "4"  # 设置OpenMP线程数
os.environ["OPENBLAS_NUM_THREADS"] = "4"  # 设置OpenBLAS线程数
os.environ["MKL_NUM_THREADS"] = "6"  # 设置MKL线程数
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"  # 设置Veclib线程数
os.environ["NUMEXPR_NUM_THREADS"] = "6"  # 设置NumExpr线程数


class NpyDataset(Dataset):
    def __init__(self, data_root, bbox_shift=20):
        self.data_root = data_root  # 数据根目录
        self.gt_path = join(data_root, "gts")  # 标签路径
        self.img_path = join(data_root, "imgs")  # 图像路径
        # 获取所有npy标签文件的路径
        self.gt_path_files = sorted(
            glob.glob(join(self.gt_path, "**/*.npy"), recursive=True)
        )
        # 只保留与图像文件对应的标签文件
        self.gt_path_files = [
            file
            for file in self.gt_path_files
            if os.path.isfile(join(self.img_path, os.path.basename(file)))
        ]
        self.bbox_shift = bbox_shift  # 边界框扰动
        self.input_size = input_size  # 统一控制输入尺寸
        print(f"图像数量: {len(self.gt_path_files)}")  # 打印图像数量
        print(f"[{data_root}] 中有效样本数量: {len(self.gt_path_files)}")

    def __len__(self):
        return len(self.gt_path_files)  # 返回数据集大小

    def __getitem__(self, index):
        # 加载npy图像 (512,512, 3)，范围 [0,1]
        img_name = os.path.basename(self.gt_path_files[index])  # 获取图像文件名
        img_raw = np.load(
            join(self.img_path, img_name), "r", allow_pickle=True
        )  # 加载图像
        if img_raw.ndim == 2:
            img_raw = np.stack([img_raw] * 3, axis=-1)  # -> (H, W, 3)
        if img_raw.shape != (self.input_size, self.input_size):
            img_resized = cv2.resize(img_raw, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        # 将形状转换为 (3, H, W)
        img_resized = np.transpose( img_resized, (2, 0, 1))
        assert img_resized.shape == (3,  self.input_size, self.input_size), f"Invalid image shape: {img_resized.shape}"
        assert (
            np.max(img_resized) <= 1.0 and np.min(img_resized) >= 0.0
        ), "图像应归一化到 [0, 1]"
        assert img_resized.dtype == np.float32 or img_resized.dtype == np.float64, "图像应为浮点数"
        assert img_resized.min() > -10 and img_resized.max() < 10, "图像值范围异常"

        gt = np.load(
            self.gt_path_files[index], "r", allow_pickle=True
        )  # 加载标签，可能有多个标签 [0, 1, 4, 5...]，形状 (256, 256)
        if gt.shape != (self.input_size, self.input_size):
            gt = cv2.resize(gt, (self.input_size, self.input_size), interpolation=cv2.INTER_NEAREST)

        assert img_name == os.path.basename(self.gt_path_files[index]), (
            "图像与标签名称不匹配" + self.gt_path_files[index] + self.npy_files[index]
        )
        label_ids = np.unique(gt)[1:]  # 获取标签ID
        gt2D = np.uint8(
            gt == random.choice(label_ids.tolist())
        )  # 只选择一个标签
        assert np.max(gt2D) == 1 and np.min(gt2D) == 0.0, "真值应为 0 或 1"
        y_indices, x_indices = np.where(gt2D > 0)  # 获取非零标签的索引
        x_min, x_max = np.min(x_indices), np.max(x_indices)  # 获取x方向的最小最大值
        y_min, y_max = np.min(y_indices), np.max(y_indices)  # 获取y方向的最小最大值
        # 对边界框坐标添加扰动
        H, W = gt2D.shape  # 获取高度和宽度
        x_min = max(0, x_min - random.randint(0, self.bbox_shift))  # 添加扰动，确保不小于0
        x_max = min(W, x_max + random.randint(0, self.bbox_shift))  # 添加扰动，确保不超过宽度
        y_min = max(0, y_min - random.randint(0, self.bbox_shift))  # 添加扰动，确保不小于0
        y_max = min(H, y_max + random.randint(0, self.bbox_shift))  # 添加扰动，确保不超过高度
        bboxes = np.array([x_min, y_min, x_max, y_max])  # 创建边界框数组
        return (
            torch.tensor(img_resized).float(),  # 返回图像张量
            torch.tensor(gt2D[None, :, :]).long(),  # 返回真值张量
            torch.tensor(bboxes).float(),  # 返回边界框张量
            img_name,  # 返回图像名称
        )

# %% 设置参数解析器
parser = argparse.ArgumentParser()  # 创建参数解析器
parser.add_argument(
    "-i",
    "--tr_npy_path",
    type=str,
    default="datapreprocess/amos22_sliced_by_organ/organ_01/train_slices",
    help="训练npy文件的路径；包含两个子文件夹：gts和imgs",
)
parser.add_argument("-task_name", type=str, default="MedSAM-onNewData")  # 任务名称
parser.add_argument("-model_type", type=str, default="vit_b")  # 模型类型
parser.add_argument(
    "-checkpoint", type=str, default="work_dir/MedSAM/medsam_vit_b.pth"  # 检查点路径
)
# parser.add_argument('-device', type=str, default='cuda:0')  # 设备类型（注释掉）
parser.add_argument(
    "--load_pretrain", type=bool, default=True, help="加载预训练模型"
)
parser.add_argument("-pretrain_model_path", type=str, default="")  # 预训练模型路径
parser.add_argument("-work_dir", type=str, default="./work_dir")  # 工作目录
# 训练参数
parser.add_argument("-num_epochs", type=int, default=50)  # 训练轮数
parser.add_argument("-batch_size", type=int, default=2)  # 批大小
parser.add_argument("-num_workers", type=int, default=0)  # 工作线程数
# 优化器参数
parser.add_argument(
    "-weight_decay", type=float, default=0.01, help="权重衰减（默认: 0.01）"
)
parser.add_argument(
    "-lr", type=float, default=0.0001, metavar="LR", help="学习率（绝对值学习率）"
)
parser.add_argument(
    "-use_wandb", type=bool, default=False, help="使用wandb监控训练"
)
parser.add_argument("-use_amp", action="store_true", default=False, help="使用自动混合精度")
parser.add_argument(
    "--resume", type=str, default="", help="从检查点恢复训练"
)
parser.add_argument("--device", type=str, default="cuda:3")  # 设备类型
args = parser.parse_args()  # 解析参数

if args.use_wandb:
    import wandb  # 导入wandb库

    wandb.login()  # 登录wandb
    wandb.init(
        project=args.task_name,  # 初始化wandb项目
        config={
            "lr": args.lr,  # 学习率
            "batch_size": args.batch_size,  # 批大小
            "data_path": args.tr_npy_path,  # 数据路径
            "model_type": args.model_type,  # 模型类型
        },
    )

# %% 设置模型进行训练
run_id = datetime.now().strftime("%Y%m%d-%H%M")  # 获取当前时间
model_save_path = join(args.work_dir, args.task_name + "-" + run_id)  # 模型保存路径
device = torch.device(args.device)  # 设置设备

# %% 设置模型
class MedSAM(nn.Module):
    def __init__(
        self,
        image_encoder,
        mask_decoder,
        prompt_encoder,
    ):
        super().__init__()  # 初始化父类
        self.image_encoder = image_encoder  # 图像编码器
        self.mask_decoder = mask_decoder  # 掩膜解码器
        self.prompt_encoder = prompt_encoder  # 提示编码器
        # 冻结提示编码器的参数
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False

    def forward(self, image, box):
        image_embedding = self.image_encoder(image)  # 编码图像，输出形状 (B, 256, 64, 64)
        # 不计算提示编码器的梯度
        with torch.no_grad():
            box_torch = torch.as_tensor(box, dtype=torch.float32, device=image.device)  # 将边界框转换为张量
            if len(box_torch.shape) == 2:
                box_torch = box_torch[:, None, :]  # 添加维度 (B, 1, 4)

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=box_torch,  # 输入边界框
                masks=None,
            )
        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,  # 输入图像嵌入
            image_pe=self.prompt_encoder.get_dense_pe(),  # 输入图像位置嵌入
            sparse_prompt_embeddings=sparse_embeddings,  # 稀疏提示嵌入
            dense_prompt_embeddings=dense_embeddings,  # 密集提示嵌入
            multimask_output=False,  # 多掩膜输出
        )
        ori_res_masks = F.interpolate(
            low_res_masks,
            size=(image.shape[2], image.shape[3]),  # 调整掩膜到原图像大小
            mode="bilinear",
            align_corners=False,
        )
        return ori_res_masks  # 返回原始分辨率的掩膜

def main():
    os.makedirs(model_save_path, exist_ok=True)  # 创建模型保存目录
    shutil.copyfile(
        __file__, join(model_save_path, run_id + "_" + os.path.basename(__file__))  # 复制当前文件
    )

    sam_model = sam_model_registry[args.model_type](checkpoint=args.checkpoint)  # 获取SAM模型
    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.mask_decoder,
        prompt_encoder=sam_model.prompt_encoder,
    ).to(device)  # 实例化MedSAM模型并移动到指定设备

    # # 加载保存的最佳模型参数
    # MODEL_PATH = "work_dir/MedSAM-onNewData-20250410-2159/medsam_model_best.pth"
    # checkpoint = torch.load(MODEL_PATH, map_location=device)
    # medsam_model.load_state_dict(checkpoint, strict=False)

    medsam_model.train()  # 设置模型为训练模式

    print(
        "总参数数量: ",
        sum(p.numel() for p in medsam_model.parameters()),  # 打印总参数数量
    )  # 93735472
    print(
        "可训练参数数量: ",
        sum(p.numel() for p in medsam_model.parameters() if p.requires_grad),  # 打印可训练参数数量
    )  # 93729252

    img_mask_encdec_params = list(medsam_model.image_encoder.parameters()) + list(  # 获取图像编码器和掩膜解码器的参数
        medsam_model.mask_decoder.parameters()
    )
    optimizer = torch.optim.AdamW(  # 创建AdamW优化器
        img_mask_encdec_params, lr=args.lr, weight_decay=args.weight_decay
    )
    print(
        "图像编码器和掩膜解码器参数数量: ",
        sum(p.numel() for p in img_mask_encdec_params if p.requires_grad),  # 打印参数数量
    )  # 93729252
    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")  # 创建Dice损失
    # 交叉熵损失
    bce_loss_fn = nn.BCELoss(reduction="mean")
    ce_loss = nn.BCEWithLogitsLoss(reduction="mean")  # 创建BCE损失
    # %% 训练
    num_epochs = args.num_epochs  # 获取训练轮数
    iter_num = 0  # 初始化迭代计数
    losses = []  # 初始化损失列表
    best_loss = 1e10  # 初始化最佳损失
    train_dataset = NpyDataset(args.tr_npy_path)  # 创建训练数据集

    print("训练样本数量: ", len(train_dataset))  # 打印训练样本数量
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,  # 创建数据加载器
        shuffle=True,
        num_workers=args.num_workers,  # 工作线程数
        pin_memory=True,  # 针对CUDA优化
    )

    start_epoch = 0  # 初始化开始轮数
    if args.resume is not None:
        if os.path.isfile(args.resume):  # 如果指定了恢复训练的检查点
            ## 将模型加载到指定的单GPU上
            checkpoint = torch.load(args.resume, map_location=device)  # 加载检查点
            start_epoch = checkpoint["epoch"] + 1  # 获取开始的轮数
            medsam_model.load_state_dict(checkpoint["model"])  # 加载模型状态
            optimizer.load_state_dict(checkpoint["optimizer"])  # 加载优化器状态
    if args.use_amp:  # 如果使用自动混合精度
        scaler = torch.cuda.amp.GradScaler()  # 创建缩放器

    for epoch in range(start_epoch, num_epochs):  # 训练循环
        epoch_loss = 0  # 初始化每轮损失
        for step, (image, gt2D, boxes, _) in enumerate(tqdm(train_dataloader)):  # 遍历数据加载器
            optimizer.zero_grad()  # 清空梯度
            boxes_np = boxes.detach().cpu().numpy()  # 获取边界框
            image, gt2D = image.to(device), gt2D.to(device)  # 移动到设备
            if args.use_amp:  # 如果使用自动混合精度
                ## AMP
                with torch.autocast(device_type="cuda", dtype=torch.float16):  # 使用混合精度计算
                    medsam_pred = medsam_model(image, boxes_np)  # 前向传播
                    print(f"gt2D shape: {gt2D.shape}")  # 输出 IOU 掩码的形状
                    print(f"ori_res_masks shape: {medsam_pred.shape}")
                    loss = seg_loss(medsam_pred, gt2D) + ce_loss(  # 计算损失
                        medsam_pred, gt2D.float()
                    )

                    background_loss = bce_loss_fn(1 - torch.sigmoid(medsam_pred), (1 - gt2D).float())
                    loss += background_loss

                scaler.scale(loss).backward()  # 缩放损失反向传播
                scaler.step(optimizer)  # 优化器更新
                scaler.update()  # 更新缩放器
                optimizer.zero_grad()  # 清空梯度
            else:  # 如果不使用自动混合精度
                medsam_pred = medsam_model(image, boxes_np)  # 前向传播
                loss = seg_loss(medsam_pred, gt2D) + ce_loss(medsam_pred, gt2D.float())  # 计算损失
                background_loss = bce_loss_fn(1 - torch.sigmoid(medsam_pred), (1 - gt2D).float())
                loss += background_loss
                loss.backward()  # 反向传播
                optimizer.step()  # 优化器更新
                optimizer.zero_grad()  # 清空梯度

            epoch_loss += loss.item()  # 累加损失
            iter_num += 1  # 迭代计数加1

        epoch_loss /= step  # 计算平均损失
        losses.append(epoch_loss)  # 记录损失
        if args.use_wandb:  # 如果使用wandb
            wandb.log({"epoch_loss": epoch_loss})  # 记录损失
        print(
            f'Time: {datetime.now().strftime("%Y%m%d-%H%M")}, Epoch: {epoch}, Loss: {epoch_loss}'  # 打印当前时间、轮数和损失
        )
        ## 保存最新模型
        checkpoint = {
            "model": medsam_model.state_dict(),  # 保存模型状态
            "optimizer": optimizer.state_dict(),  # 保存优化器状态
            "epoch": epoch,  # 当前轮数
        }
        torch.save(checkpoint, join(model_save_path, "medsam_model_latest.pth"))  # 保存最新模型
        ## 保存最佳模型
        if epoch_loss < best_loss:  # 如果当前损失小于最佳损失
            best_loss = epoch_loss  # 更新最佳损失
            checkpoint = {
                "model": medsam_model.state_dict(),  # 保存模型状态
                "optimizer": optimizer.state_dict(),  # 保存优化器状态
                "epoch": epoch,  # 当前轮数
            }
            torch.save(checkpoint, join(model_save_path, "medsam_model_best.pth"))  # 保存最佳模型

        # %% 绘制损失曲线
        plt.plot(losses)  # 绘制损失曲线
        plt.title("Dice + Cross Entropy Loss")  # 设置标题
        plt.xlabel("Epoch")  # 设置x轴标签
        plt.ylabel("Loss")  # 设置y轴标签
        plt.savefig(join(model_save_path, args.task_name + "train_loss.png"))  # 保存损失曲线
        plt.close()  # 关闭图形

if __name__ == "__main__":  # 主程序入口

    base_path = "datapreprocess/amos22_sliced_by_organ"
    for organ_id in range(1, 16):
        organ_name = f'organ_{organ_id:02d}'
        train_path = os.path.join(base_path, organ_name, "train_slices")
        if not os.path.exists(train_path):
            print(f"❌ 跳过 {organ_name}，路径不存在")
            continue

        print(f"\n🔧 正在训练：{organ_name}")
        # 修改训练路径
        args.tr_npy_path = train_path
        args.task_name = f"MedSAM-{organ_name}"

        # 更新保存路径和时间戳
        run_id = datetime.now().strftime("%Y%m%d-%H%M")
        model_save_path = os.path.join(args.work_dir, args.task_name + "-" + run_id)
        main()  # 执行主函数
