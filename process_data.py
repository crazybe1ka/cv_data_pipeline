import os
import cv2
import json


def process_images(input_path, output_path, target_size=(640, 640)):
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    images_info = []

    files = [f for f in os.listdir(input_path) if f.lower().endswith(
        ('.png', '.jpg', '.jpeg')
    )]

    print(f'Найдено изображений: {len(files)}')

    for i, filename in enumerate(files, 1):
        new_name = f'img_{i:03d}.jpg'

        img = cv2.imread(os.path.join(input_path, filename))

        if img is None:
            continue

        height, width = img.shape[:2]
        if (width, height) != target_size:
            img = cv2.resize(img, target_size)
            print(f'Ресайз {filename} -> {target_size}')

        cv2.imwrite(os.path.join(output_path, new_name), img)

        annotation = {
            'file_name': new_name,
            'status': 'pre-labeled',
            'annotations': [
                {
                    'label': 'road_sign',
                    'bbox': [100, 100, 200, 200]
                }
            ]
        }
        images_info.append(annotation)

    with open(os.path.join(
        output_path, 'annotations.json'),
        'w', encoding='utf-8'
    ) as f:
        json.dump(images_info, f, indent=4, ensure_ascii=False)

    print(f'Обработка завершена. Данные сохранены в {output_path}')


if __name__ == '__main__':
    process_images('raw_data', 'processed_data')
