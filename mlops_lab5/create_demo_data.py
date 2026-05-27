from PIL import Image
import numpy as np
import os

classes = ['beagle', 'poodle']

for split in ['train', 'val']:
    for cls in classes:
        path = f'data/dogs/{split}/{cls}'
        os.makedirs(path, exist_ok=True)

        count = 20 if split == 'train' else 8

        for i in range(count):
            img = np.random.randint(
                0,
                255,
                (128, 128, 3),
                dtype=np.uint8
            )

            image = Image.fromarray(img)
            image.save(f'{path}/{cls}_{i}.jpg')

print("Demo dataset створено!")