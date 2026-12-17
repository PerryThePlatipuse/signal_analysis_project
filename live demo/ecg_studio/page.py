"""Load the interface embedded in the device firmware."""

from pathlib import Path


def load_page():
    header = Path(__file__).resolve().parent.parent / 'firmware/ECG_StickS3/page.h'
    source = header.read_text(encoding='utf-8')
    return source.split('R"PAGE(', 1)[1].rsplit(')PAGE";', 1)[0]
