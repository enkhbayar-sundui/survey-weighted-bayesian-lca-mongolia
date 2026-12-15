# -*- coding: utf-8 -*-
"""Төслийн үндсэн хавтас (B). Анхдагчаар энэ хавтасны эх хавтас; HSES_LCA_ROOT орчны
хувьсагчаар өөрчилж болно. data/, out/, tab/, fig/, sim/ дэд хавтсыг автоматаар үүсгэнэ."""
import os
ROOT = os.environ.get("HSES_LCA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = ROOT.rstrip("/\\") + "/"
for _d in ("data", "out", "tab", "fig", "sim"):
    os.makedirs(os.path.join(ROOT, _d), exist_ok=True)
