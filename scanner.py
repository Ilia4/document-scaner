from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QFileDialog,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


def order_points(points):
    """
    Располагает четыре точки в порядке:
    верхняя левая, верхняя правая,
    нижняя правая, нижняя левая.
    """
    points = np.asarray(points, dtype=np.float32)

    if len(points) != 4:
        raise ValueError("Необходимо передать ровно 4 точки")

    sums = points[:, 0] + points[:, 1]
    differences = points[:, 1] - points[:, 0]

    top_left = points[np.argmin(sums)]
    top_right = points[np.argmin(differences)]
    bottom_right = points[np.argmax(sums)]
    bottom_left = points[np.argmax(differences)]

    return np.array(
        [top_left, top_right, bottom_right, bottom_left],
        dtype=np.float32,
    )


class DocumentScanner:
    """Обработка изображения документа."""

    def __init__(self, path: str):
        self.path = path
        self.name = Path(path).stem

        self.image = None
        self.result = None
        self.ordered_points = None

    def load_image(self):
        """Загружает изображение с поддержкой Unicode-путей Windows."""
        try:
            data = np.fromfile(self.path, dtype=np.uint8)
            self.image = cv.imdecode(data, cv.IMREAD_COLOR)
        except Exception:
            self.image = None

        if self.image is None:
            self._load_with_pillow()

        if self.image is None:
            raise ValueError("Не удалось открыть изображение")

        print(f"Изображение загружено: {self.path}")

    def _load_with_pillow(self):
        """Запасной способ загрузки, в том числе для HEIC."""
        try:
            pil_image = Image.open(self.path).convert("RGB")
            rgb_image = np.array(pil_image)

            self.image = cv.cvtColor(
                rgb_image,
                cv.COLOR_RGB2BGR,
            )

        except Exception as error:
            raise ValueError(
                "Не удалось открыть изображение.\n\n"
                f"Файл: {self.path}\n\n"
                "Если используется HEIC/HEIF, установите pillow-heif.\n\n"
                f"Ошибка: {error}"
            ) from error

    def detect_document_points(self):
        """
        Пытается автоматически определить четыре угла документа.

        Если точный четырёхугольник не найден,
        используется приблизительный прямоугольник.
        """
        if self.image is None:
            raise ValueError("Сначала загрузите изображение")

        image = self.image
        height, width = image.shape[:2]

        max_side = 1600
        scale = min(1.0, max_side / max(width, height))

        if scale < 1.0:
            small = cv.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv.INTER_AREA,
            )
        else:
            small = image.copy()

        contours = self._get_document_contours(small)

        if not contours:
            print("Контуры документа не найдены")
            return None

        image_area = small.shape[0] * small.shape[1]

        quadrilateral = self._find_quadrilateral(
            contours,
            image_area,
        )

        if quadrilateral is not None:
            quadrilateral /= scale

            print("Документ найден автоматически")

            return quadrilateral.tolist()

        fallback = self._get_fallback_rectangle(
            contours,
            image_area,
        )

        if fallback is None:
            print("Документ автоматически найти не удалось")
            return None

        fallback /= scale

        print(
            "Точный контур не найден. "
            "Поставлены приблизительные углы."
        )

        return fallback.tolist()

    @staticmethod
    def _get_document_contours(image):
        """
        Получает кандидатов на контур документа
        двумя способами: Canny и HSV.
        """
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

        gray = cv.GaussianBlur(
            gray,
            (5, 5),
            0,
        )

        edges = cv.Canny(
            gray,
            50,
            150,
        )

        edge_kernel = cv.getStructuringElement(
            cv.MORPH_RECT,
            (5, 5),
        )

        edges = cv.morphologyEx(
            edges,
            cv.MORPH_CLOSE,
            edge_kernel,
            iterations=2,
        )

        edge_contours, _ = cv.findContours(
            edges,
            cv.RETR_LIST,
            cv.CHAIN_APPROX_SIMPLE,
        )

        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)

        paper_mask = cv.inRange(
            hsv,
            (0, 0, 120),
            (180, 100, 255),
        )

        mask_kernel = cv.getStructuringElement(
            cv.MORPH_RECT,
            (7, 7),
        )

        paper_mask = cv.morphologyEx(
            paper_mask,
            cv.MORPH_CLOSE,
            mask_kernel,
            iterations=2,
        )

        mask_contours, _ = cv.findContours(
            paper_mask,
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_SIMPLE,
        )

        contours = list(edge_contours) + list(mask_contours)

        return sorted(
            contours,
            key=cv.contourArea,
            reverse=True,
        )

    @staticmethod
    def _find_quadrilateral(contours, image_area):
        """Ищет большой выпуклый контур из четырёх точек."""
        epsilon_values = (
            0.015,
            0.02,
            0.025,
            0.03,
            0.04,
            0.05,
        )

        for contour in contours[:40]:
            area = cv.contourArea(contour)

            if area < image_area * 0.08:
                continue

            if area > image_area * 0.98:
                continue

            perimeter = cv.arcLength(
                contour,
                True,
            )

            for epsilon_factor in epsilon_values:
                approximate = cv.approxPolyDP(
                    contour,
                    epsilon_factor * perimeter,
                    True,
                )

                if len(approximate) != 4:
                    continue

                if not cv.isContourConvex(approximate):
                    continue

                points = approximate.reshape(
                    4,
                    2,
                ).astype(np.float32)

                return order_points(points)

        return None

    @staticmethod
    def _get_fallback_rectangle(contours, image_area):
        """
        Если нормальный четырёхугольник не найден,
        строит минимальный повёрнутый прямоугольник.
        """
        for contour in contours:
            area = cv.contourArea(contour)

            if area < image_area * 0.08:
                continue

            if area > image_area * 0.98:
                continue

            rectangle = cv.minAreaRect(contour)

            box = cv.boxPoints(
                rectangle,
            ).astype(np.float32)

            return order_points(box)

        return None

    def set_points(self, points):
        """Устанавливает четыре точки документа."""
        self.ordered_points = order_points(points)

    def transform_document(self):
        """Исправляет перспективу документа."""
        if self.image is None:
            raise ValueError("Изображение не загружено")

        if self.ordered_points is None:
            raise ValueError("Сначала выберите углы документа")

        (
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        ) = self.ordered_points

        width_top = np.linalg.norm(
            top_right - top_left
        )

        width_bottom = np.linalg.norm(
            bottom_right - bottom_left
        )

        height_left = np.linalg.norm(
            bottom_left - top_left
        )

        height_right = np.linalg.norm(
            bottom_right - top_right
        )

        width = int(
            max(width_top, width_bottom)
        )

        height = int(
            max(height_left, height_right)
        )

        if width <= 0 or height <= 0:
            raise ValueError(
                "Получены некорректные размеры документа"
            )

        destination_points = np.array(
            [
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ],
            dtype=np.float32,
        )

        perspective_matrix = cv.getPerspectiveTransform(
            self.ordered_points,
            destination_points,
        )

        self.result = cv.warpPerspective(
            self.image,
            perspective_matrix,
            (width, height),
            borderValue=(255, 255, 255),
        )

    def enhance_document(self):
        """Выравнивает освещение, делает фон белым и очищает края."""
        if self.result is None:
            raise ValueError(
                "Сначала выполните преобразование документа"
            )

        image = self.result.astype(np.float32)

        height, width = image.shape[:2]


        sigma = max(
            20.0,
            min(width, height) * 0.04,
        )

        normalized = np.zeros_like(
            image,
            dtype=np.float32,
        )


        for channel in range(3):
            source_channel = image[:, :, channel]


            background = cv.GaussianBlur(
                source_channel,
                (0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
                borderType=cv.BORDER_REPLICATE,
            )


            background = np.maximum(
                background,
                1.0,
            )


            normalized[:, :, channel] = (
                source_channel
                / background
                * 255.0
            )

        normalized = np.clip(
            normalized,
            0,
            255,
        )


        gamma = 1.25

        normalized = (
            255.0
            * np.power(
                normalized / 255.0,
                gamma,
            )
        )

        result = np.clip(
            normalized,
            0,
            255,
        ).astype(np.uint8)


        # Очистка тёмных зазоров по краям документа


        height, width = result.shape[:2]


        border_size = max(
            5,
            int(min(width, height) * 0.015),
        )

        gray = cv.cvtColor(
            result,
            cv.COLOR_BGR2GRAY,
        )


        border_mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )


        border_mask[:border_size, :] = 255


        border_mask[-border_size:, :] = 255


        border_mask[:, :border_size] = 255


        border_mask[:, -border_size:] = 255


        dark_mask = (
            gray < 210
        ).astype(np.uint8) * 255


        border_artifacts = cv.bitwise_and(
            border_mask,
            dark_mask,
        )

        result[
            border_artifacts > 0
        ] = (
            255,
            255,
            255,
        )

        self.result = result

    def save_pdf(self, output_path: str):
        """Сохраняет обработанный документ на страницу A4."""
        if self.result is None:
            raise ValueError("Нет готового скана")

        if not output_path.lower().endswith(".pdf"):
            output_path += ".pdf"

        rgb_image = cv.cvtColor(
            self.result,
            cv.COLOR_BGR2RGB,
        )

        scan = Image.fromarray(
            rgb_image
        )

        a4_width = 2480
        a4_height = 3508

        if scan.width > scan.height:
            page_width = a4_height
            page_height = a4_width
        else:
            page_width = a4_width
            page_height = a4_height

        margin = 70

        available_width = page_width - margin * 2
        available_height = page_height - margin * 2

        scale = min(
            available_width / scan.width,
            available_height / scan.height,
        )

        new_width = int(
            scan.width * scale
        )

        new_height = int(
            scan.height * scale
        )

        scan = scan.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

        page = Image.new(
            "RGB",
            (page_width, page_height),
            (255, 255, 255),
        )

        x = (page_width - new_width) // 2
        y = (page_height - new_height) // 2

        page.paste(
            scan,
            (x, y),
        )

        page.save(
            output_path,
            "PDF",
            resolution=300.0,
        )


def cv_to_qimage(image):
    """Преобразует изображение OpenCV в QImage."""
    rgb_image = cv.cvtColor(
        image,
        cv.COLOR_BGR2RGB,
    )

    height, width, channels = rgb_image.shape

    bytes_per_line = (
        channels * width
    )

    qimage = QImage(
        rgb_image.data,
        width,
        height,
        bytes_per_line,
        QImage.Format.Format_RGB888,
    )

    return qimage.copy()


class ImageCanvas(QWidget):
    """Область для отображения изображения и выбора углов."""

    def __init__(self):
        super().__init__()

        self.setMinimumSize(
            700,
            500,
        )

        self.setMouseTracking(
            True
        )

        self.qimage = None

        self.image_width = 0
        self.image_height = 0

        self.points = []

        self.drag_index = None
        self.on_points_changed = None

    def set_image(self, image):
        """Устанавливает новое изображение."""
        self.qimage = cv_to_qimage(
            image
        )

        (
            self.image_height,
            self.image_width,
        ) = image.shape[:2]

        self.points = []
        self.drag_index = None

        self.update()
        self.notify_points()

    def set_points(self, points):
        """Устанавливает точки, найденные автоматически."""
        self.points = [
            [
                float(point[0]),
                float(point[1]),
            ]
            for point in points
        ]

        self.drag_index = None

        self.update()
        self.notify_points()

    def clear_points(self):
        """Удаляет все выбранные точки."""
        self.points = []
        self.drag_index = None

        self.update()
        self.notify_points()

    def notify_points(self):
        """Сообщает главному окну количество точек."""
        if self.on_points_changed is not None:
            self.on_points_changed(
                len(self.points)
            )

    def get_image_rect(self):
        """Возвращает область, в которой изображение показано в окне."""
        if self.qimage is None:
            return None

        widget_width = self.width()
        widget_height = self.height()

        scale = min(
            widget_width / self.image_width,
            widget_height / self.image_height,
        )

        display_width = (
            self.image_width * scale
        )

        display_height = (
            self.image_height * scale
        )

        x = (
            widget_width - display_width
        ) / 2

        y = (
            widget_height - display_height
        ) / 2

        return QRectF(
            x,
            y,
            display_width,
            display_height,
        )

    def image_to_widget(self, point):
        """Переводит координаты изображения в координаты окна."""
        image_rect = self.get_image_rect()

        if image_rect is None:
            return None

        x = (
            image_rect.left()
            + point[0]
            / self.image_width
            * image_rect.width()
        )

        y = (
            image_rect.top()
            + point[1]
            / self.image_height
            * image_rect.height()
        )

        return QPointF(
            x,
            y,
        )

    def widget_to_image(self, position):
        """Переводит координаты мыши в координаты изображения."""
        image_rect = self.get_image_rect()

        if image_rect is None:
            return None

        if not image_rect.contains(position):
            return None

        normalized_x = (
            position.x() - image_rect.left()
        ) / image_rect.width()

        normalized_y = (
            position.y() - image_rect.top()
        ) / image_rect.height()

        image_x = (
            normalized_x * self.image_width
        )

        image_y = (
            normalized_y * self.image_height
        )

        image_x = max(
            0,
            min(
                self.image_width - 1,
                image_x,
            ),
        )

        image_y = max(
            0,
            min(
                self.image_height - 1,
                image_y,
            ),
        )

        return [
            image_x,
            image_y,
        ]

    def ordered_for_display(self):
        """Возвращает точки в правильном порядке для рисования рамки."""
        if len(self.points) != 4:
            return None

        return order_points(
            self.points
        )

    def paintEvent(self, event):
        """Рисует изображение, рамку и точки."""
        painter = QPainter(self)

        painter.fillRect(
            self.rect(),
            QColor(30, 30, 30),
        )

        if self.qimage is None:
            painter.setPen(
                QColor(220, 220, 220)
            )

            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Выберите фотографию документа",
            )

            return

        image_rect = self.get_image_rect()

        painter.drawImage(
            image_rect,
            self.qimage,
        )

        ordered_points = (
            self.ordered_for_display()
        )

        if ordered_points is not None:
            painter.setPen(
                QPen(
                    QColor(0, 220, 80),
                    3,
                )
            )

            for index in range(4):
                point_1 = self.image_to_widget(
                    ordered_points[index]
                )

                point_2 = self.image_to_widget(
                    ordered_points[
                        (index + 1) % 4
                    ]
                )

                painter.drawLine(
                    point_1,
                    point_2,
                )

        for index, point in enumerate(
            self.points
        ):
            widget_point = (
                self.image_to_widget(
                    point
                )
            )

            painter.setBrush(
                QBrush(
                    QColor(255, 60, 60)
                )
            )

            painter.setPen(
                QPen(
                    QColor(255, 255, 255),
                    2,
                )
            )

            painter.drawEllipse(
                widget_point,
                9,
                9,
            )

            painter.drawText(
                QPointF(
                    widget_point.x() + 13,
                    widget_point.y() - 13,
                ),
                str(index + 1),
            )

    def mousePressEvent(self, event):
        """Создаёт новую точку или начинает перемещение существующей."""
        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self.qimage is None:
            return

        mouse_position = event.position()

        nearest_index = None
        nearest_distance = float("inf")

        for index, point in enumerate(
            self.points
        ):
            widget_point = (
                self.image_to_widget(
                    point
                )
            )

            dx = (
                widget_point.x()
                - mouse_position.x()
            )

            dy = (
                widget_point.y()
                - mouse_position.y()
            )

            distance = np.hypot(
                dx,
                dy,
            )

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_index = index

        if (
            nearest_index is not None
            and nearest_distance < 25
        ):
            self.drag_index = (
                nearest_index
            )

            return

        if len(self.points) >= 4:
            return

        image_point = self.widget_to_image(
            mouse_position
        )

        if image_point is None:
            return

        self.points.append(
            image_point
        )

        self.update()
        self.notify_points()

    def mouseMoveEvent(self, event):
        """Перемещает выбранную точку."""
        if self.drag_index is None:
            return

        image_point = self.widget_to_image(
            event.position()
        )

        if image_point is None:
            return

        self.points[
            self.drag_index
        ] = image_point

        self.update()

    def mouseReleaseEvent(self, event):
        """Заканчивает перемещение точки."""
        self.drag_index = None


class PreviewDialog(QDialog):
    """Окно предварительного просмотра скана."""

    def __init__(self, image, parent=None):
        super().__init__(parent)

        self.setWindowTitle(
            "Предпросмотр скана"
        )

        self.resize(
            900,
            700,
        )

        layout = QVBoxLayout(
            self
        )

        canvas = ImageCanvas()

        canvas.set_image(
            image
        )

        canvas.setEnabled(
            False
        )

        layout.addWidget(
            canvas
        )


class MainWindow(QMainWindow):
    """Главное окно приложения."""

    def __init__(self):
        super().__init__()

        self.scanner = None

        self.setWindowTitle(
            "Document Scanner"
        )

        self.resize(
            1200,
            850,
        )

        central_widget = QWidget()

        self.setCentralWidget(
            central_widget
        )

        main_layout = QVBoxLayout(
            central_widget
        )

        buttons_layout = QHBoxLayout()

        self.open_button = QPushButton(
            "Выбрать фото"
        )

        self.auto_button = QPushButton(
            "Найти углы автоматически"
        )

        self.reset_button = QPushButton(
            "Сбросить точки"
        )

        self.create_button = QPushButton(
            "Создать PDF"
        )

        self.auto_button.setEnabled(
            False
        )

        self.reset_button.setEnabled(
            False
        )

        self.create_button.setEnabled(
            False
        )

        buttons_layout.addWidget(
            self.open_button
        )

        buttons_layout.addWidget(
            self.auto_button
        )

        buttons_layout.addWidget(
            self.reset_button
        )

        buttons_layout.addWidget(
            self.create_button
        )

        buttons_layout.addStretch()

        main_layout.addLayout(
            buttons_layout
        )

        self.status_label = QLabel(
            "Выберите фотографию документа"
        )

        main_layout.addWidget(
            self.status_label
        )

        self.canvas = ImageCanvas()

        self.canvas.on_points_changed = (
            self.points_changed
        )

        main_layout.addWidget(
            self.canvas,
            1,
        )

        self.open_button.clicked.connect(
            self.open_image
        )

        self.auto_button.clicked.connect(
            self.auto_detect
        )

        self.reset_button.clicked.connect(
            self.canvas.clear_points
        )

        self.create_button.clicked.connect(
            self.create_pdf
        )

    def points_changed(self, count):
        """Обновляет интерфейс после изменения количества точек."""
        if self.scanner is None:
            self.status_label.setText(
                "Выберите фотографию документа"
            )

            self.create_button.setEnabled(
                False
            )

            return

        if count < 4:
            self.status_label.setText(
                f"Выберите 4 угла документа. "
                f"Выбрано: {count}/4"
            )

            self.create_button.setEnabled(
                False
            )

            return

        self.status_label.setText(
            "Готово. При необходимости "
            "поправьте углы мышкой."
        )

        self.create_button.setEnabled(
            True
        )

    def open_image(self):
        """Открывает фотографию и запускает автоматический поиск."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите фотографию",
            "",
            (
                "Изображения "
                "(*.jpg *.jpeg *.png *.bmp "
                "*.webp *.tif *.tiff "
                "*.heic *.heif);;"
                "Все файлы (*.*)"
            ),
        )

        if not path:
            return

        try:
            scanner = DocumentScanner(
                path
            )

            scanner.load_image()

            self.scanner = scanner

            self.canvas.set_image(
                scanner.image
            )

            self.auto_button.setEnabled(
                True
            )

            self.reset_button.setEnabled(
                True
            )

            self.setWindowTitle(
                f"Document Scanner — "
                f"{Path(path).name}"
            )

            self.auto_detect()

        except Exception as error:
            QMessageBox.critical(
                self,
                "Ошибка",
                str(error),
            )

    def auto_detect(self):
        """Автоматически устанавливает предполагаемые углы документа."""
        if self.scanner is None:
            return

        try:
            points = (
                self.scanner.detect_document_points()
            )

            if points is None:
                self.status_label.setText(
                    "Автоматически найти документ "
                    "не удалось. Выберите углы вручную."
                )

                return

            self.canvas.set_points(
                points
            )

            self.status_label.setText(
                "Документ найден автоматически. "
                "Поправьте углы мышкой при необходимости."
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Ошибка автоматического поиска",
                str(error),
            )

    def create_pdf(self):
        """Обрабатывает документ и сохраняет PDF."""
        if self.scanner is None:
            return

        if len(self.canvas.points) != 4:
            QMessageBox.warning(
                self,
                "Недостаточно точек",
                "Выберите 4 угла документа",
            )

            return

        default_path = str(
            Path(
                self.scanner.path
            ).with_suffix(".pdf")
        )

        output_path, _ = (
            QFileDialog.getSaveFileName(
                self,
                "Сохранить PDF",
                default_path,
                "PDF (*.pdf)",
            )
        )

        if not output_path:
            return

        try:
            self.scanner.set_points(
                self.canvas.points
            )

            self.scanner.transform_document()

            self.scanner.enhance_document()

            self.scanner.save_pdf(
                output_path
            )

            preview = PreviewDialog(
                self.scanner.result,
                self,
            )

            preview.exec()

            QMessageBox.information(
                self,
                "Готово",
                f"PDF сохранён:\n{output_path}",
            )

        except Exception as error:
            QMessageBox.critical(
                self,
                "Ошибка обработки",
                str(error),
            )
