// Generated from configs by build-catalog.cjs.
const FlowCatalog = {
  "baseline": {
    "experiment": {
      "group": "IP-001",
      "name": "baseline",
      "description": "IXI T1 双轴 ×2，横纵双路径等权融合",
      "seed": 28,
      "output_root": "runs"
    },
    "runtime": {
      "device": "cpu",
      "threads": 1,
      "mixed_precision": false,
      "deterministic": false
    },
    "data": {
      "datasets_root": "datasets",
      "datasets": [
        "IXI"
      ],
      "manifest": null,
      "root": "data/raw",
      "modality": "T1",
      "central_slices": null,
      "prefetch": false
    },
    "preprocessing": {
      "patch_size": 64,
      "degradation_device": "cpu",
      "chunk_slices": 8
    },
    "degradation": {
      "family": "F",
      "scale": [
        2,
        2
      ],
      "random_scales": [],
      "swap_axes": false,
      "frequency_cutoff": "auto",
      "random_cutoff": null
    },
    "augmentation": {
      "flip_x_probability": 0,
      "flip_y_probability": 0,
      "rotate90_probability": 0,
      "noise_probability": 1,
      "noise_min": 0,
      "noise_max": 0.01
    },
    "model": {
      "name": "ip001",
      "params": {
        "width": 32,
        "depth": 4,
        "kernel_size": 3,
        "residual_scale": 0.1
      },
      "init_checkpoint": null
    },
    "training": {
      "epochs": 1,
      "batch_size": 1,
      "tasks": [
        "x",
        "y",
        "xy"
      ],
      "gradient_clip": null
    },
    "optimizer": {
      "name": "Adam",
      "lr": 0.0001,
      "weight_decay": 0,
      "betas": [
        0.9,
        0.999
      ],
      "eps": 1e-8,
      "momentum": 0,
      "nesterov": false
    },
    "scheduler": {
      "name": "none"
    },
    "loss": {
      "auxiliary": 0.1
    },
    "checkpoint": {
      "save_best": true,
      "save_last": true,
      "save_interval": null,
      "resume_from": null
    },
    "debug": {
      "input_pairs": 0
    }
  },
  "no_noise": {
    "extends": "baseline.json",
    "experiment": {
      "name": "no_noise",
      "description": "只关闭训练时的 LR 高斯噪声"
    },
    "augmentation": {
      "noise_max": 0
    }
  },
  "no_auxiliary": {
    "extends": "baseline.json",
    "experiment": {
      "name": "no_auxiliary",
      "description": "只关闭分量辅助监督"
    },
    "loss": {
      "auxiliary": 0
    }
  },
  "scale4": {
    "extends": "baseline.json",
    "experiment": {
      "name": "scale4",
      "description": "IXI T1 双轴 ×4"
    },
    "degradation": {
      "scale": [
        4,
        4
      ]
    }
  },
  "adamw_cosine": {
    "extends": "baseline.json",
    "experiment": {
      "name": "adamw_cosine",
      "description": "第二阶段组合示例，使用随机截止频率、概率加噪和余弦退火"
    },
    "degradation": {
      "frequency_cutoff": 0.9,
      "random_cutoff": [
        0.8,
        1
      ]
    },
    "augmentation": {
      "noise_probability": 0.5,
      "noise_min": 0.002,
      "noise_max": 0.012
    },
    "model": {
      "params": {
        "kernel_size": 5,
        "residual_scale": 0.2
      }
    },
    "training": {
      "epochs": 10,
      "gradient_clip": 1
    },
    "optimizer": {
      "name": "AdamW",
      "weight_decay": 0.01
    },
    "scheduler": {
      "name": "CosineAnnealingLR",
      "t_max": 10,
      "eta_min": 0.000001
    },
    "checkpoint": {
      "save_interval": 5
    }
  },
  "input_preview": {
    "extends": "../IP-001/baseline.json",
    "experiment": {
      "name": "input_preview",
      "output_root": "runs/previews",
      "description": "小模型人工核对输入与 HR，按 3 个任务共抽取 6 对"
    },
    "data": {
      "central_slices": 3
    },
    "model": {
      "params": {
        "width": 4,
        "depth": 1
      }
    },
    "preprocessing": {
      "patch_size": null
    },
    "augmentation": {
      "flip_x_probability": 1,
      "rotate90_probability": 0.5,
      "noise_probability": 0.5
    },
    "degradation": {
      "random_cutoff": [
        0.8,
        1
      ]
    },
    "debug": {
      "input_pairs": 6
    }
  },
  "smoke": {
    "extends": "../IP-001/baseline.json",
    "experiment": {
      "name": "smoke",
      "description": "只用于验证流程，不能作为模型对照结果"
    },
    "data": {
      "central_slices": 1
    },
    "preprocessing": {
      "patch_size": 16
    },
    "model": {
      "params": {
        "width": 4,
        "depth": 1
      }
    },
    "training": {
      "epochs": 1,
      "batch_size": 1
    }
  },
  "direct": {
    "extends": "../IP-001/baseline.json",
    "experiment": {
      "group": "baselines",
      "name": "direct",
      "description": "Direct 对照，沿用 IP-001 的数据、倍率和训练预算，仅监督最终图像"
    },
    "model": {
      "name": "direct"
    },
    "loss": {
      "auxiliary": 0
    }
  }
};
