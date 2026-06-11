#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交通标志数据集生成器 V3.0
========================
功能：批量读取多张独立交通标志图片，自动增强，生成 PyTorch 分类数据集

支持最多20个独立标签，每个标签支持自定义增强数量

作者：Python Vision Engineer
版本：3.0.0
"""

import os
import sys
import shutil
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import pandas as pd
import albumentations as A

# ==================== 配置 ====================
class Config:
    """项目配置类"""
    
    # 输入图片路径 - 支持 glob pattern
    INPUT_PATTERN = "signs/*.jpg"
    
    # 分割参数（已废弃，现为独立图片）
    GRID_ROWS = 1
    GRID_COLS = 1
    
    # 标签上限
    MAX_LABELS = 20
    
    # 图像处理参数
    TARGET_SIZE = (224, 224)  # 宽 × 高
    
    # 数据增强参数
    AUGMENTATION_COUNT = 10  # 每个原图生成10张增强图
    
    # 数据集划分比例
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.2
    
    # 输出目录
    OUTPUT_DIR = "traffic_sign_dataset"
    TRAIN_DIR = "train"
    VAL_DIR = "val"
    LABELS_FILE = "labels.csv"
    README_FILE = "README.md"


# ==================== 日志配置 ====================
def setup_logging() -> logging.Logger:
    """配置日志系统"""
    logger = logging.getLogger("TrafficSignDataset")
    logger.setLevel(logging.INFO)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger


# ==================== 依赖安装 ====================
def install_dependencies(logger: logging.Logger) -> None:
    """自动安装项目依赖"""
    required_packages = [
        "opencv-python",
        "albumentations",
        "pandas",
        "numpy"
    ]
    
    logger.info("检查并安装依赖...")
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            logger.info(f"  ✓ {package} 已安装")
        except ImportError:
            logger.info(f"  安装 {package}...")
            os.system(f"pip install {package} -q")
            logger.info(f"  ✓ {package} 安装完成")


# ==================== 目录创建 ====================
def create_directories(base_dir: Path, labels: List[str], logger: logging.Logger) -> Dict[str, Path]:
    """创建所有必需的目录结构"""
    logger.info("创建目录结构...")
    
    dirs = {}
    dirs['base'] = base_dir
    dirs['train'] = base_dir / Config.TRAIN_DIR
    dirs['val'] = base_dir / Config.VAL_DIR
    
    # 按标签创建子目录
    for label_name in labels:
        dirs[f'train_{label_name}'] = dirs['train'] / label_name
        dirs[f'val_{label_name}'] = dirs['val'] / label_name
    
    # 创建所有目录
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"  ✓ 目录结构已创建: {len(dirs)} 个目录")
    
    return dirs


def cleanup_directories(dirs: Dict[str, Path], logger: logging.Logger) -> None:
    """清理已存在的目录（重新运行时）"""
    for dir_path in [dirs['train'], dirs['val']]:
        if dir_path.exists():
            shutil.rmtree(dir_path)
            logger.info(f"  已清理: {dir_path}")


# ==================== 图像处理 ====================
def load_image(image_path: Path, logger: logging.Logger) -> Optional[np.ndarray]:
    """加载图像文件"""
    if not image_path.exists():
        logger.error(f"图像文件不存在: {image_path}")
        return None
    
    image = cv2.imread(str(image_path))
    if image is None:
        logger.error(f"无法读取图像: {image_path}")
        return None
    
    logger.info(f"成功加载图像: {image_path}")
    logger.info(f"  图像尺寸: {image.shape[1]}×{image.shape[0]}, 通道数: {image.shape[2]}")
    return image


def preprocess_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    预处理图像：缩放到目标尺寸
    """
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    return resized


# ==================== 数据增强 ====================
def get_augmentation_transforms():
    """
    获取数据增强变换管道
    
    变换组合：
    - RandomRotate90: 随机90度旋转
    - Rotate: ±15° 旋转
    - HorizontalFlip: 水平翻转
    - RandomBrightnessContrast: 亮度/对比度调整 (±15%)
    - GaussNoise: 高斯噪声
    - GaussianBlur: 高斯模糊
    - RandomScale: 轻微缩放 (0.9-1.0)
    """
    transform = A.Compose([
        # 旋转增强
        A.RandomRotate90(p=0.5),
        A.Rotate(
            limit=15, 
            border_mode=cv2.BORDER_CONSTANT, 
            value=(255, 255, 255),  # 白色填充
            p=0.7
        ),
        # 翻转增强
        A.HorizontalFlip(p=0.5),
        
        # 颜色增强
        A.RandomBrightnessContrast(
            brightness_limit=0.15,  # 亮度 ±15%
            contrast_limit=0.15,    # 对比度 ±15%
            p=0.7
        ),
        
        # 噪声增强
        A.GaussNoise(
            var_limit=(10.0, 30.0),  # 噪声方差
            p=0.5
        ),
        
        # 模糊增强
        A.GaussianBlur(
            blur_limit=(3, 5),
            p=0.3
        ),
        
        # 缩放增强 (恢复到目标尺寸)
        A.Resize(
            height=Config.TARGET_SIZE[1],
            width=Config.TARGET_SIZE[0],
            p=1.0
        ),
    ])
    return transform


def augment_image(image: np.ndarray, aug_count: int, logger: logging.Logger) -> List[np.ndarray]:
    """
    对单张图像进行数据增强
    
    Args:
        image: 输入图像 (RGB)
        aug_count: 增强图数量
        logger: 日志记录器
    
    Returns:
        增强后的图像列表
    """
    transform = get_augmentation_transforms()
    
    augmented_images = []
    
    for i in range(aug_count):
        try:
            # 应用变换
            transformed = transform(image=image)
            aug_img = transformed['image']
            
            # 缩放回目标尺寸
            aug_img = cv2.resize(aug_img, Config.TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
            
            augmented_images.append(aug_img)
        except Exception as e:
            logger.warning(f"  增强变换失败 [{i}]: {e}")
    
    return augmented_images


# ==================== 数据集划分 ====================
def split_dataset(
    original_count: int, 
    augmented_count: int,
    train_ratio: float, 
    logger: logging.Logger
) -> Tuple[int, int, int, int]:
    """
    划分训练集和验证集
    
    Returns:
        (train_original, val_original, train_aug, val_aug)
    """
    # 原始图像划分
    train_original = int(original_count * train_ratio)
    val_original = original_count - train_original
    
    # 增强图像划分
    train_aug = int(augmented_count * train_ratio)
    val_aug = augmented_count - train_aug
    
    logger.info(f"数据集划分:")
    logger.info(f"  原始图: 训练集 {train_original}, 验证集 {val_original}")
    logger.info(f"  增强图: 训练集 {train_aug}, 验证集 {val_aug}")
    
    return train_original, val_original, train_aug, val_aug


# ==================== 标签文件生成 ====================
def generate_labels_csv(data: List[Tuple[str, str]], output_path: Path, logger: logging.Logger) -> None:
    """
    生成 labels.csv 标签文件
    
    格式: filename,label
    """
    df = pd.DataFrame(data, columns=['filename', 'label'])
    df.to_csv(output_path, index=False, encoding='utf-8')
    logger.info(f"标签文件已生成: {output_path}")


# ==================== README生成 ====================
def generate_readme(output_dir: Path, labels: List[str], logger: logging.Logger) -> None:
    """生成 README.md 说明文档"""
    readme_content = f"""# 交通标志数据集

## 概述
本数据集通过 {len(labels)} 张独立交通标志图片自动生成，包含 {len(labels)} 类标志。

## 数据集结构
```
traffic_sign_dataset/
├── train/                   # 训练集
│   ├── 标签名称1/
│   │   ├── 标签名称1.png       # 原始图
│   │   └── 标签名称1_aug*.png  # 增强图
│   └── ...
├── val/                     # 验证集
├── labels.csv               # 标签文件
└── README.md
```

## 标签列表
"""
    
    for i, label in enumerate(labels):
        readme_content += f"- {i+1}. {label}\n"
    
    readme_content += f"""
## 处理参数
- 目标尺寸: {Config.TARGET_SIZE[0]}×{Config.TARGET_SIZE[1]} 像素
- 格式: PNG
- 每张原图增强数量: {Config.AUGMENTATION_COUNT} 张
- 训练集/验证集比例: {Config.TRAIN_RATIO}/{Config.VAL_RATIO}

## 数据增强方法
- RandomRotate90: 随机90度旋转 (p=0.5)
- Rotate ±15°: 旋转 (p=0.7)
- HorizontalFlip: 水平翻转 (p=0.5)
- RandomBrightnessContrast: 亮度/对比度 (p=0.7)
- GaussNoise: 高斯噪声 (p=0.5)
- GaussianBlur: 高斯模糊 (p=0.3)
- RandomScale: 轻微缩放 (p=0.3)

## 使用方法
```python
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

# 加载数据集
dataset = datasets.ImageFolder(root='traffic_sign_dataset/train')

# 使用 DataLoader
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

## 生成时间
自动生成
"""
    
    readme_path = output_dir / Config.README_FILE
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    logger.info(f"README 已生成: {readme_path}")


# ==================== 主处理流程 ====================
def process_pipeline(logger: logging.Logger) -> bool:
    """
    完整的数据集生成流程 - 支持独立图片上传
    """
    try:
        # 1. 安装依赖
        install_dependencies(logger)
        
        # 2. 查找输入图片
        input_dir = Path("signs")
        if not input_dir.exists():
            input_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"已创建输入目录: {input_dir}")
            logger.info(f"请将交通标志图片放入 {input_dir} 目录，图片文件名即为标签名")
            logger.info(f"支持的格式: .jpg, .png")
            return False
        
        # 获取所有图片文件
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
            image_files.extend(input_dir.glob(ext))
        
        if not image_files:
            logger.error(f"未找到图片文件，请将图片放入 {input_dir} 目录")
            return False
        
        # 限制标签数量
        if len(image_files) > Config.MAX_LABELS:
            logger.warning(f"图片数量 ({len(image_files)}) 超过上限 ({Config.MAX_LABELS})，将只处理前 {Config.MAX_LABELS} 张")
            image_files = sorted(image_files)[:Config.MAX_LABELS]
        
        # 提取标签名
        labels = []
        for img_file in image_files:
            label_name = img_file.stem  # 文件名（不含扩展名）
            labels.append(label_name)
        
        logger.info(f"找到 {len(labels)} 个标签:")
        for i, label in enumerate(labels):
            logger.info(f"  {i+1}. {label}")
        
        # 3. 创建输出目录
        base_dir = Path(Config.OUTPUT_DIR)
        dirs = create_directories(base_dir, labels, logger)
        
        # 4. 清理旧数据（如果存在）
        cleanup_directories(dirs, logger)
        create_directories(base_dir, labels, logger)
        
        # 5. 处理每张图片
        logger.info("=" * 50)
        logger.info("开始处理图片...")
        logger.info("=" * 50)
        
        all_files = []  # (filename, label) 列表
        total_aug_count = 0
        
        for img_file in image_files:
            label_name = img_file.stem
            logger.info(f"\n处理: {img_file.name} -> 标签: {label_name}")
            
            # 加载图像
            image = load_image(img_file, logger)
            if image is None:
                continue
            
            # 预处理：缩放到目标尺寸
            processed = preprocess_image(image, Config.TARGET_SIZE)
            
            # 转换为 RGB（Albumentations 使用 RGB）
            rgb_img = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            
            # 保存原始图像
            original_filename = f"{label_name}.png"
            
            # 随机决定原始图放训练集还是验证集
            is_train_original = np.random.random() < Config.TRAIN_RATIO
            
            if is_train_original:
                output_path = dirs['train'] / label_name / original_filename
            else:
                output_path = dirs['val'] / label_name / original_filename
            
            cv2.imwrite(str(output_path), processed)
            all_files.append((original_filename if is_train_original else f"../val/{label_name}/{original_filename}", label_name))
            logger.info(f"  ✓ 保存原始图: {original_filename} ({'train' if is_train_original else 'val'})")
            
            # 数据增强
            logger.info(f"  开始增强 ({Config.AUGMENTATION_COUNT} 张)...")
            aug_images = augment_image(rgb_img, Config.AUGMENTATION_COUNT, logger)
            total_aug_count += len(aug_images)
            
            # 划分训练/验证集
            train_aug_count = int(len(aug_images) * Config.TRAIN_RATIO)
            
            # 保存增强图像
            for idx, aug_img in enumerate(aug_images):
                aug_filename = f"{label_name}_aug{idx}.png"
                
                # 转换回 BGR 保存
                aug_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                
                if idx < train_aug_count:
                    output_path = dirs['train'] / label_name / aug_filename
                    all_files.append((f"{label_name}/{aug_filename}", label_name))
                else:
                    output_path = dirs['val'] / label_name / aug_filename
                    all_files.append((f"../val/{label_name}/{aug_filename}", label_name))
                
                cv2.imwrite(str(output_path), aug_bgr)
            
            logger.info(f"  ✓ 完成: 1原始 + {len(aug_images)}增强")
        
        # 6. 生成标签文件
        logger.info("=" * 50)
        logger.info("生成标签文件...")
        logger.info("=" * 50)
        
        # 修正文件路径为相对路径
        corrected_files = []
        for filepath, label in all_files:
            # 统一为相对于数据集根目录的路径
            if filepath.startswith('../val/'):
                corrected_files.append((filepath, label))
            else:
                corrected_files.append((filepath, label))
        
        generate_labels_csv(corrected_files, base_dir / Config.LABELS_FILE, logger)
        
        # 生成 README
        generate_readme(base_dir, labels, logger)
        
        # 7. 统计信息
        total_images = len(labels) * (1 + Config.AUGMENTATION_COUNT)
        train_images = sum(1 for f, _ in all_files if '/train/' in f or f.startswith('train'))
        val_images = sum(1 for f, _ in all_files if '/val/' in f or f.startswith('val'))
        
        logger.info("=" * 50)
        logger.info("数据集生成完成！")
        logger.info("=" * 50)
        logger.info(f"输出目录: {base_dir.absolute()}")
        logger.info(f"标签数量: {len(labels)}")
        logger.info(f"原始图像: {len(labels)} 张")
        logger.info(f"增强图像: {total_aug_count} 张")
        logger.info(f"总图像数: {total_images} 张")
        
        return True
        
    except Exception as e:
        logger.error(f"处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


# ==================== 入口点 ====================
def main():
    """主入口函数"""
    print("=" * 60)
    print("  交通标志数据集生成器 V3.0")
    print("  支持独立图片上传，自动增强")
    print("=" * 60)
    print()
    
    logger = setup_logging()
    success = process_pipeline(logger)
    
    if success:
        print()
        print("=" * 60)
        print("  ✓ 数据集生成成功！")
        print("=" * 60)
    else:
        print()
        print("=" * 60)
        print("  ✗ 数据集生成失败，请检查错误信息")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    main()
