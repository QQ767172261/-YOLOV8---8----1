![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fc81f7bedc3d406cb34b5201fb3a0206.png)
基于YOLOV8的道路缺陷检测系统本项目已经训练好模型，配置好环境可直接使用，运行效果见图像

种类一共分为8类[“检查井”、“网块”、“裂纹块”、“坑洼”、“裂纹”、坑洼块、“网”、“其他”]
项目介绍：
软件：Pycharm+Anaconda
环境：python=3.9 opencv-python PyQt5 torch1.9
文件：
1.完整程序文件（.py等
2.UI界面源文件、图标（.ui、.qrc、.py等）
3.测试图片、视频文件（.jpeg、.mp4、.avi等）

病虫害种类一共分为8类[“检查井”、“网块”、“裂纹块”、“坑洼”、“裂纹”、坑洼块、“网”、“其他”]

功能： 系统可用于道路缺陷检测; 支持图片、视频及摄像头进行检测，同时支持图片的批量检测: 界面可实时显示目标位置、目标总数、置信度、用时等信息: 支持图片或者视频的检测结果保存;
①选择图片进行对于道路缺陷检测。
①选择文件夹批量进行对于道路缺陷检测。
②选择视频进行对于道路缺陷检测。
③摄像头进行检测对于道路缺陷检测。

主程序文件

```bash
import sys
import os
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QTableWidgetItem
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
import numpy as np
from ultralytics import YOLO
from ui_mainwindow import Ui_MainWindow

class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setupUi(self)
        
        # 初始化YOLOv8模型
        self.model = YOLO('best.pt')
        
        # 设置类别名称
        self.class_names = ["检查井", "网块", "裂纹块", "坑洼", "裂纹", "坑洼块", "网", "其他"]
        
        # 连接按钮信号槽
        self.pushButton_select_image.clicked.connect(self.select_image)
        self.pushButton_select_folder.clicked.connect(self.select_folder)
        self.pushButton_select_video.clicked.connect(self.select_video)
        self.pushButton_start_camera.clicked.connect(self.start_camera)
        self.pushButton_stop_camera.clicked.connect(self.stop_camera)
        self.pushButton_save_results.clicked.connect(self.save_results)
        
        # 初始化定时器
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # 初始化变量
        self.image_path = None
        self.video_path = None
        self.folder_path = None
        self.cap = None
        self.results = []

    def select_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png);;All Files (*)", options=options)
        if file_path:
            self.image_path = file_path
            self.process_image(file_path)

    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append((image_path, annotated_frame))

    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if folder_path:
            self.folder_path = folder_path
            self.batch_process_images(folder_path)

    def batch_process_images(self, folder_path):
        image_files = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        for image_file in image_files:
            image_path = os.path.join(folder_path, image_file)
            frame = cv2.imread(image_path)
            results = self.model(frame)
            annotated_frame = self.draw_annotations(frame, results)
            self.display_image(annotated_frame)
            self.results.append((image_path, annotated_frame))
            time.sleep(0.1)  # 控制处理速度

    def select_video(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_path:
            self.video_path = file_path
            self.process_video(file_path)

    def process_video(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            results = self.model(frame)
            annotated_frame = self.draw_annotations(frame, results)
            self.display_image(annotated_frame)
            self.results.append((video_path, annotated_frame))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.cap.release()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def stop_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.label_display.clear()

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append(('camera', annotated_frame))

    def draw_annotations(self, frame, results):
        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                r = box.xyxy[0].astype(int)
                cls = int(box.cls[0])
                conf = box.conf[0]
                
                label = f"{self.class_names[cls]} {conf:.2f}"
                color = (0, 255, 0)
                cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, 2)
                cv2.putText(frame, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return frame

    def display_image(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.label_display.setPixmap(pixmap.scaled(self.label_display.width(), self.label_display.height()))

    def save_results(self):
        if not self.results:
            QMessageBox.warning(self, "警告", "没有检测结果可供保存")
            return
        
        options = QFileDialog.Options()
        dir_path = QFileDialog.getExistingDirectory(self, "选择保存路径", options=options)
        if dir_path:
            for idx, (source, frame) in enumerate(self.results):
                filename = f"result_{idx}.jpg"
                save_path = os.path.join(dir_path, filename)
                cv2.imwrite(save_path, frame)
            QMessageBox.information(self, "成功", "检测结果已保存")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())




```
好的，了解了你的需求。你已经有一个基于YOLOv8的道路缺陷检测系统，并且模型已经训练好，环境也已经配置好，可以直接使用。以下是详细的项目介绍和代码实现。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6a7a8aa19c56465e82f97595f4a61251.png)

### 项目介绍
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f42c163d5b96477b9cb9f1a626bcb771.png)

#### 系统概述
- **软件**: PyCharm + Anaconda
- **环境**: Python=3.9, opencv-python, PyQt5, torch==1.9
- **功能**:
  - 支持图片、视频及摄像头进行道路缺陷检测。
  - 支持图片的批量检测。
  - 界面可实时显示目标位置、目标总数、置信度、用时等信息。
  - 支持图片或视频的检测结果保存。
- **病虫害种类**:
  - `检查井`
  - `网块`
  - `裂纹块`
  - `坑洼`
  - `裂纹`
  - `坑洼块`
  - `网`
  - `其他`
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fe9ee2b3e3df45e4b57d106b29f1a04f.png)

#### 文件结构
```
road_defect_detection/
├── main.py
├── ui_mainwindow.ui
├── ui_mainwindow.py
├── resources.qrc
├── resources_rc.py
├── test_images/
│   ├── image1.jpeg
│   ├── image2.jpeg
│   └── ...
├── test_videos/
│   ├── video1.mp4
│   ├── video2.avi
│   └── ...
├── best.pt
└── requirements.txt
```

### 安装依赖项

首先，确保你已经安装了所有必要的依赖项。你可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：
```
opencv-python
PyQt5
torch==1.9
ultralytics
```

### 主程序文件 (`main.py`)



### UI界面源文件 (`ui_mainwindow.ui` 和 `resources.qrc`)

假设你已经有了 `ui_mainwindow.ui` 和 `resources.qrc` 文件，可以通过以下命令将其转换为 `.py` 文件：

```bash
pyuic5 ui_mainwindow.ui -o ui_mainwindow.py
pyrcc5 resources.qrc -o resources_rc.py
```

#### `ui_mainwindow.ui` 示例
这是一个简单的UI设计示例，包含以下几个部分：
- 图像/视频显示区域 (`QLabel`)
- 按钮 (`QPushButton`)：选择图片、选择文件夹、选择视频、开始摄像头、停止摄像头、保存结果
- 表格 (`QTableWidget`)：显示检测结果详情

你可以使用 Qt Designer 创建这个界面，并保存为 `ui_mainwindow.ui`。

#### `resources.qrc` 示例
这是一个资源文件，包含图标和其他资源。

```xml
<RCC>
    <qresource prefix="/">
        <file>icons/icon.png</file>
    </qresource>
</RCC>
```

### 测试图片、视频文件

将测试图片和视频文件放在 `test_images` 和 `test_videos` 文件夹中。

### 模型权重文件 (`best.pt`)

确保 `best.pt` 文件在项目的根目录下。

### 运行步骤总结

1. **克隆项目仓库**（如果有的话）：
   ```bash
   git clone https://github.com/yourusername/road_defect_detection.git
   cd road_defect_detection
   ```

2. **安装依赖项**：
   ```bash
   pip install -r requirements.txt
   ```

3. **运行主程序**：
   ```bash
   python main.py
   ```

4. **操作界面**：
   - 选择图片进行检测。
   - 选择文件夹批量检测。
   - 选择视频进行检测。
   - 使用摄像头进行实时检测。
   - 保存检测结果。

希望这些详细的信息和代码能够帮助你顺利实施和优化你的道路缺陷检测系统。如果你有任何进一步的问题或需要更多帮助，请随时提问！

### 示意图

虽然无法直接生成图像，但你可以参考以下示意图来设计你的UI界面：

![外链图片转存失败,源站可能有防盗链机制,建议将图片保存下来直接上传](https://img-home.csdnimg.cn/images/20230724024159.png?origin_url=https%3A%2F%2Fimg.alicdn.com%2Fimgextra%2Fi1%2FO1CN01UHJZzK1GgXwWpLlP6_!!6000000007303-2-o.png&pos_id=img-4I5PmZ3D-1734573911450)

### 结果展示

你可以通过以下方式查看演示视频：
- 请求你提供的演示视频链接或文件。

希望这些详细的指导和代码示例能帮助你成功实现和优化你的道路缺陷检测项目。如果有任何问题或需要进一步的帮助，请随时告诉我！
