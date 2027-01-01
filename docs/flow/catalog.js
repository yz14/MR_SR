// Generated from configs by build-catalog.cjs.
const FlowCatalog = {
  "baseline": {
    "experiment": {
      "group": "IP-001",
      "name": "baseline",
      "mode": "train",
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
    "inference": {
      "s6": false,
      "smooth": false,
      "smooth_checkpoint": null,
      "smooth_sha256": null,
      "b6_5": false,
      "directional_windows": false,
      "d100": false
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
    "overfit": {
      "cases": 1,
      "slices_per_case": 3,
      "steps": 250,
      "interval_steps": 25
    },
    "debug": {
      "input_pairs": 0,
      "health": {
        "enabled": false,
        "interval_steps": 20,
        "module_gradients": true,
        "parameter_updates": true,
        "update_interval_steps": 100,
        "loss_breakdown": true
      },
      "prediction_preview": {
        "enabled": false,
        "interval_epochs": 1,
        "train_samples": 6,
        "val_samples": 6,
        "fixed_samples": true,
        "show_error_maps": true,
        "error_multiplier": 4,
        "save_png": true,
        "save_html": true
      },
      "model_probes": {
        "enabled": false,
        "interval_epochs": 5,
        "samples": 6
      },
      "activations": {
        "enabled": false,
        "interval_steps": 100,
        "modules": [
          "*"
        ],
        "samples": 1
      },
      "module_updates": {
        "enabled": false,
        "interval_steps": 100,
        "modules": [
          "*"
        ]
      },
      "gradient_conflict": {
        "enabled": false,
        "interval_epochs": 5,
        "interval_steps": 25,
        "samples": 1,
        "include_components": true
      },
      "deep_probes": {
        "enabled": false,
        "interval_epochs": 5,
        "samples": 6,
        "oracle_block": 8
      },
      "train_eval": {
        "enabled": false,
        "patients": 4,
        "interval_epochs": 1
      },
      "evaluation": {
        "baseline": false,
        "per_patient": false
      },
      "augmentation_stats": {
        "enabled": false,
        "save_windows": true,
        "low_foreground_fraction": 0.01
      },
      "lineage": {
        "enabled": false,
        "snapshot_source": false
      }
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
const FlowSchema = {"$defs":{"Activations":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_steps":{"default":100,"exclusiveMinimum":0,"type":"integer"},"modules":{"items":{"minLength":1,"pattern":"\\S","type":"string"},"minItems":1,"type":"array"},"samples":{"default":1,"maximum":64,"minimum":1,"type":"integer"}},"type":"object"},"Augmentation":{"additionalProperties":false,"properties":{"flip_x_probability":{"default":0,"maximum":1,"minimum":0,"type":"number"},"flip_y_probability":{"default":0,"maximum":1,"minimum":0,"type":"number"},"rotate90_probability":{"default":0,"maximum":1,"minimum":0,"type":"number"},"noise_probability":{"default":1,"maximum":1,"minimum":0,"type":"number"},"noise_min":{"default":0,"minimum":0,"type":"number"},"noise_max":{"anyOf":[{"minimum":0,"type":"number"},{"type":"null"}],"default":null}},"type":"object"},"AugmentationStats":{"additionalProperties":false,"properties":{"save_windows":{"default":true,"type":"boolean"},"enabled":{"default":false,"type":"boolean"},"low_foreground_fraction":{"default":0.01,"maximum":1,"minimum":0,"type":"number"}},"type":"object"},"Backbone":{"additionalProperties":false,"properties":{"width":{"default":32,"exclusiveMinimum":0,"type":"integer"},"depth":{"default":4,"exclusiveMinimum":0,"type":"integer"},"kernel_size":{"default":3,"exclusiveMinimum":0,"type":"integer"},"residual_scale":{"default":0.1,"minimum":0,"type":"number"}},"type":"object"},"Checkpoint":{"additionalProperties":false,"properties":{"save_best":{"default":true,"type":"boolean"},"save_last":{"default":true,"type":"boolean"},"save_interval":{"anyOf":[{"exclusiveMinimum":0,"type":"integer"},{"type":"null"}],"default":null},"resume_from":{"anyOf":[{"minLength":1,"pattern":"\\S","type":"string"},{"type":"null"}],"default":null}},"type":"object"},"Constant":{"additionalProperties":false,"properties":{"name":{"const":"none","default":"none","type":"string"}},"type":"object"},"Cosine":{"additionalProperties":false,"properties":{"name":{"const":"CosineAnnealingLR","type":"string"},"t_max":{"exclusiveMinimum":0,"type":"integer"},"eta_min":{"default":0,"minimum":0,"type":"number"}},"type":"object"},"Data":{"additionalProperties":false,"properties":{"datasets_root":{"default":"datasets","minLength":1,"pattern":"\\S","type":"string"},"datasets":{"items":{"minLength":1,"pattern":"\\S","type":"string"},"type":"array"},"manifest":{"anyOf":[{"minLength":1,"pattern":"\\S","type":"string"},{"type":"null"}],"default":null},"root":{"default":"data/raw","minLength":1,"pattern":"\\S","type":"string"},"modality":{"anyOf":[{"minLength":1,"pattern":"\\S","type":"string"},{"type":"null"}],"default":null},"central_slices":{"anyOf":[{"exclusiveMinimum":0,"type":"integer"},{"type":"null"}],"default":null},"prefetch":{"default":false,"type":"boolean"}},"type":"object"},"Debug":{"additionalProperties":false,"properties":{"input_pairs":{"default":0,"maximum":64,"minimum":0,"type":"integer"},"health":{"$ref":"#/$defs/Health"},"prediction_preview":{"$ref":"#/$defs/PredictionPreview"},"model_probes":{"$ref":"#/$defs/ModelProbes"},"activations":{"$ref":"#/$defs/Activations"},"module_updates":{"$ref":"#/$defs/ModuleSampling"},"gradient_conflict":{"$ref":"#/$defs/GradientConflict"},"deep_probes":{"$ref":"#/$defs/DeepProbes"},"train_eval":{"$ref":"#/$defs/TrainEval"},"evaluation":{"$ref":"#/$defs/EvaluationLog"},"augmentation_stats":{"$ref":"#/$defs/AugmentationStats"},"lineage":{"$ref":"#/$defs/Lineage"}},"type":"object"},"DeepProbes":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_epochs":{"default":5,"exclusiveMinimum":0,"type":"integer"},"samples":{"default":6,"maximum":64,"minimum":1,"type":"integer"},"oracle_block":{"default":8,"maximum":1024,"minimum":1,"type":"integer"}},"type":"object"},"Degradation":{"additionalProperties":false,"properties":{"family":{"default":"F","enum":["F","B"],"type":"string"},"scale":{"default":[2,2],"items":{"minimum":2,"type":"integer"},"maxItems":2,"minItems":2,"type":"array"},"random_scales":{"items":{"minimum":2,"type":"integer"},"type":"array"},"swap_axes":{"default":false,"type":"boolean"},"frequency_cutoff":{"anyOf":[{"const":"auto","type":"string"},{"exclusiveMinimum":0,"maximum":1,"type":"number"}],"default":"auto"},"random_cutoff":{"anyOf":[{"items":{"exclusiveMinimum":0,"maximum":1,"type":"number"},"maxItems":2,"minItems":2,"type":"array"},{"type":"null"}],"default":null}},"type":"object"},"EvaluationLog":{"additionalProperties":false,"properties":{"baseline":{"default":false,"type":"boolean"},"per_patient":{"default":false,"type":"boolean"}},"type":"object"},"Experiment":{"additionalProperties":false,"properties":{"group":{"pattern":"^[\\w][\\w.-]{0,63}$","type":"string"},"name":{"pattern":"^[\\w][\\w.-]{0,63}$","type":"string"},"mode":{"default":"train","enum":["train","overfit"],"type":"string"},"description":{"default":"","type":"string"},"seed":{"default":28,"maximum":18446744073709552000,"minimum":0,"type":"integer"},"output_root":{"default":"runs","minLength":1,"pattern":"\\S","type":"string"}},"type":"object"},"GradientConflict":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_epochs":{"default":5,"exclusiveMinimum":0,"type":"integer"},"interval_steps":{"default":25,"exclusiveMinimum":0,"type":"integer"},"samples":{"default":1,"maximum":64,"minimum":1,"type":"integer"},"include_components":{"default":true,"type":"boolean"}},"type":"object"},"Health":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_steps":{"default":20,"exclusiveMinimum":0,"type":"integer"},"module_gradients":{"default":true,"type":"boolean"},"parameter_updates":{"default":true,"type":"boolean"},"update_interval_steps":{"default":100,"exclusiveMinimum":0,"type":"integer"},"loss_breakdown":{"default":true,"type":"boolean"}},"type":"object"},"Inference":{"additionalProperties":false,"properties":{"s6":{"default":false,"type":"boolean"},"smooth":{"default":false,"type":"boolean"},"smooth_checkpoint":{"anyOf":[{"pattern":"\\S","type":"string"},{"type":"null"}],"default":null},"smooth_sha256":{"anyOf":[{"pattern":"^[a-f0-9]{64}$","type":"string"},{"type":"null"}],"default":null},"b6_5":{"default":false,"type":"boolean"},"directional_windows":{"default":false,"type":"boolean"},"d100":{"default":false,"type":"boolean"}},"type":"object"},"Lineage":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"snapshot_source":{"default":false,"type":"boolean"}},"type":"object"},"Loss":{"additionalProperties":false,"properties":{"auxiliary":{"default":0.1,"minimum":0,"type":"number"}},"type":"object"},"Model":{"additionalProperties":false,"properties":{"name":{"default":"ip001","enum":["adaptive","direct","haar","ip001","plain","progressive","three","xy","yx"],"minLength":1,"pattern":"\\S","type":"string"},"params":{"$ref":"#/$defs/Backbone"},"init_checkpoint":{"anyOf":[{"minLength":1,"pattern":"\\S","type":"string"},{"type":"null"}],"default":null}},"type":"object"},"ModelProbes":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_epochs":{"default":5,"exclusiveMinimum":0,"type":"integer"},"samples":{"default":6,"maximum":64,"minimum":1,"type":"integer"}},"type":"object"},"ModuleSampling":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_steps":{"default":100,"exclusiveMinimum":0,"type":"integer"},"modules":{"items":{"minLength":1,"pattern":"\\S","type":"string"},"minItems":1,"type":"array"}},"type":"object"},"Optimizer":{"additionalProperties":false,"properties":{"name":{"default":"Adam","enum":["Adam","AdamW","SGD"],"type":"string"},"lr":{"default":0.0001,"exclusiveMinimum":0,"type":"number"},"weight_decay":{"default":0,"minimum":0,"type":"number"},"betas":{"default":[0.9,0.999],"items":{"exclusiveMaximum":1,"minimum":0,"type":"number"},"maxItems":2,"minItems":2,"type":"array"},"eps":{"default":1e-8,"exclusiveMinimum":0,"type":"number"},"momentum":{"default":0,"minimum":0,"type":"number"},"nesterov":{"default":false,"type":"boolean"}},"type":"object"},"Overfit":{"additionalProperties":false,"properties":{"cases":{"default":1,"exclusiveMinimum":0,"type":"integer"},"slices_per_case":{"default":3,"exclusiveMinimum":0,"type":"integer"},"steps":{"default":250,"exclusiveMinimum":0,"type":"integer"},"interval_steps":{"default":25,"exclusiveMinimum":0,"type":"integer"}},"type":"object"},"Plateau":{"additionalProperties":false,"properties":{"name":{"const":"ReduceLROnPlateau","type":"string"},"factor":{"default":0.1,"exclusiveMaximum":1,"exclusiveMinimum":0,"type":"number"},"patience":{"default":10,"minimum":0,"type":"integer"},"min_lr":{"default":0,"minimum":0,"type":"number"}},"type":"object"},"PredictionPreview":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"interval_epochs":{"default":1,"exclusiveMinimum":0,"type":"integer"},"train_samples":{"default":6,"maximum":64,"minimum":0,"type":"integer"},"val_samples":{"default":6,"maximum":64,"minimum":0,"type":"integer"},"fixed_samples":{"default":true,"type":"boolean"},"show_error_maps":{"default":true,"type":"boolean"},"error_multiplier":{"default":4,"exclusiveMinimum":0,"type":"number"},"save_png":{"default":true,"type":"boolean"},"save_html":{"default":true,"type":"boolean"}},"type":"object"},"Preprocessing":{"additionalProperties":false,"properties":{"patch_size":{"anyOf":[{"exclusiveMinimum":0,"type":"integer"},{"type":"null"}],"default":null},"degradation_device":{"default":"cpu","enum":["cpu","model"],"type":"string"},"chunk_slices":{"default":8,"exclusiveMinimum":0,"type":"integer"}},"type":"object"},"Runtime":{"additionalProperties":false,"properties":{"device":{"default":"cpu","minLength":1,"pattern":"\\S","type":"string"},"threads":{"default":1,"exclusiveMinimum":0,"type":"integer"},"mixed_precision":{"anyOf":[{"type":"boolean"},{"enum":["fp16","bf16"],"type":"string"}],"default":false},"deterministic":{"default":false,"type":"boolean"}},"type":"object"},"Step":{"additionalProperties":false,"properties":{"name":{"const":"StepLR","type":"string"},"step_size":{"exclusiveMinimum":0,"type":"integer"},"gamma":{"default":0.1,"exclusiveMinimum":0,"maximum":1,"type":"number"}},"type":"object"},"TrainEval":{"additionalProperties":false,"properties":{"enabled":{"default":false,"type":"boolean"},"patients":{"anyOf":[{"exclusiveMinimum":0,"type":"integer"},{"type":"null"}],"default":4},"interval_epochs":{"default":1,"exclusiveMinimum":0,"type":"integer"}},"type":"object"},"Training":{"additionalProperties":false,"properties":{"epochs":{"default":1,"exclusiveMinimum":0,"type":"integer"},"batch_size":{"default":1,"exclusiveMinimum":0,"type":"integer"},"gradient_clip":{"anyOf":[{"exclusiveMinimum":0,"type":"number"},{"type":"null"}],"default":null},"tasks":{"default":["x","y","xy"],"enum":[["x","y","xy"],["xy"]],"items":{"type":"string"},"type":"array"}},"type":"object"}},"additionalProperties":false,"properties":{"experiment":{"$ref":"#/$defs/Experiment"},"data":{"$ref":"#/$defs/Data"},"runtime":{"$ref":"#/$defs/Runtime"},"preprocessing":{"$ref":"#/$defs/Preprocessing"},"degradation":{"$ref":"#/$defs/Degradation"},"augmentation":{"$ref":"#/$defs/Augmentation"},"model":{"$ref":"#/$defs/Model"},"inference":{"$ref":"#/$defs/Inference"},"training":{"$ref":"#/$defs/Training"},"optimizer":{"$ref":"#/$defs/Optimizer"},"scheduler":{"discriminator":{"mapping":{"CosineAnnealingLR":"#/$defs/Cosine","ReduceLROnPlateau":"#/$defs/Plateau","StepLR":"#/$defs/Step","none":"#/$defs/Constant"},"propertyName":"name"},"anyOf":[{"$ref":"#/$defs/Constant"},{"$ref":"#/$defs/Step"},{"$ref":"#/$defs/Cosine"},{"$ref":"#/$defs/Plateau"}]},"checkpoint":{"$ref":"#/$defs/Checkpoint"},"debug":{"$ref":"#/$defs/Debug"},"overfit":{"$ref":"#/$defs/Overfit"},"loss":{"$ref":"#/$defs/Loss"},"$schema":{"type":"string"},"extends":{"type":"string","minLength":1}},"type":"object","then":{"required":["experiment","data"],"properties":{"experiment":{"required":["group","name"]},"scheduler":{"oneOf":[{"$ref":"#/$defs/Constant","required":["name"]},{"$ref":"#/$defs/Step","required":["name","step_size"]},{"$ref":"#/$defs/Cosine","required":["name","t_max"]},{"$ref":"#/$defs/Plateau","required":["name"]}]}}}};
