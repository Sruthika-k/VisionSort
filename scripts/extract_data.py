import json
import base64
import os

os.makedirs('assets', exist_ok=True)
os.makedirs('screenshots', exist_ok=True)

with open('notebooks/GarbageClassification.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

img_count = 0
for cell in nb['cells']:
    for out in cell.get('outputs', []):
        if 'data' in out and 'image/png' in out['data']:
            img_data = out['data']['image/png']
            if isinstance(img_data, list):
                img_data = "".join(img_data)
            img_bytes = base64.b64decode(img_data)
            with open(f'assets/img_{img_count}.png', 'wb') as img_f:
                img_f.write(img_bytes)
            img_count += 1
