"""defect_check：把已有的 PatchCore-lite + ONNX 缺陷检测当工具用（本地推理）。

模型仓库不在本仓库里，靠 VISION_REPO / VISION_MODELS 指过去；缺失时返回结构化的
TOOL_UNAVAILABLE，让 agent 能说出"这项能力现在不可用"，而不是抛 traceback。
"""
from __future__ import annotations

import sys
from pathlib import Path

from pydantic import BaseModel, Field

from .base import ToolError, ToolSpec


class VisionArgs(BaseModel):
    image_path: str = Field(..., description="待检测图片的绝对路径")
    category: str = Field(..., description="类别，例如 bottle / screw / carpet")


def make_vision_tool(repo: str, models_dir: str, data_root: str, timeout_s: float = 30.0) -> ToolSpec:
    cache: dict[str, object] = {}

    def _load(category: str):
        if category in cache:
            return cache[category]
        repo_p, models_p = Path(repo), Path(models_dir)
        if not repo_p.exists() or not (models_p / category / "cores.npy").exists():
            raise ToolError(
                "TOOL_UNAVAILABLE",
                f"视觉模型不可用：缺少 {models_p / category / 'cores.npy'}（或 VISION_REPO 未配置）",
                {"models_dir": str(models_p), "category": category},
            )
        if str(repo_p) not in sys.path:
            sys.path.insert(0, str(repo_p))
        from src.ano.detector import Detector  # type: ignore
        from src.ano.features import FeatureSpec, OnnxFeatureExtractor  # type: ignore

        spec = FeatureSpec()
        onnx_path = models_p / "backbone_int8_dynamic.onnx"
        if not onnx_path.exists():
            onnx_path = models_p / "backbone.onnx"
        extractor = OnnxFeatureExtractor(str(onnx_path), spec)
        det = Detector.load(models_p / category, extractor, spec)
        cache[category] = det
        return det

    def handler(args: VisionArgs) -> dict:
        p = Path(args.image_path)
        root = Path(data_root) if data_root else None
        if root is not None:
            try:
                p.resolve().relative_to(root.resolve())
            except ValueError:
                raise ToolError("PATH_FORBIDDEN", f"只允许读 {root} 下的图片，拒绝 {p}")
        if not p.exists():
            raise ToolError("FILE_NOT_FOUND", f"图片不存在: {p}")
        det = _load(args.category)
        out = det.predict(p)  # type: ignore[attr-defined]
        heat = out.pop("heatmap")
        row, col = divmod(int(heat.argmax()), heat.shape[1])
        import numpy as np

        return {
            "image": p.name,
            "category": args.category,
            "score": round(float(out["score"]), 4),
            "threshold": round(float(out["threshold"]), 4),
            "is_defect": bool(out["is_defect"]),
            "hotspot": {"row": row, "col": col, "grid": int(heat.shape[0])},
            "heatmap_max": round(float(np.max(heat)), 4),
        }

    return ToolSpec(
        name="defect_check",
        description="对工业表面图片做无监督缺陷检测（PatchCore-lite + ONNX），返回异常分与阈值，用于判断是否疑似缺陷。",
        args_model=VisionArgs,
        handler=handler,
        timeout_s=timeout_s,
        tags=("vision",),
    )
