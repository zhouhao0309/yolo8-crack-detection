from ultralytics import YOLO

def main():
    # 加载YOLOv8n 目标检测预训练权重（不要用yaml，不要用分割模型！）
    model = YOLO('yolov8.yaml')    

    model.train(
        data='/root/ultralytics/mydataset/data/data.yaml', # 数据集路径是对的
        epochs=300,
        batch=64,               # 3080Ti 12G用32没问题
        imgsz=640,
        project='runs/AAAA',
        name='AAAA'
    )

if __name__ == '__main__':
    main()