import cv2
import numpy as np


class ImageLoader:
    """Класс для загрузки изображений и видеопотоков"""
    def __init__(self, source):
        self.source = source
        self.image = None

    def load_image(self):
        self.image = cv2.imread(self.source)
        if self.image is None:
            raise ValueError("Ошибка: изображение не найдено!")
        return self.image


class DefectDetector:
    """Класс для обнаружения дефектов на изображении"""
    def __init__(self, min_area=10, max_area=500):
        self.min_area = min_area
        self.max_area = max_area

    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        defects = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                defects.append((x, y, w, h))
        return defects


class DimensionChecker:
    """Класс для измерения размеров изделия"""
    def __init__(self, pixel_per_mm=5):
        self.pixel_per_mm = pixel_per_mm

    def measure(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dimensions = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            width_mm = w / self.pixel_per_mm
            height_mm = h / self.pixel_per_mm
            dimensions.append({'width': width_mm, 'height': height_mm})
        return dimensions


class ParameterValidator:
    """Класс для проверки соответствия параметрам"""
    def __init__(self, ref_width=205, ref_height=205, tolerance=5):
        self.ref_width = ref_width
        self.ref_height = ref_height
        self.tolerance = tolerance

    def validate(self, dimensions):
        for d in dimensions:
            if (abs(d['width'] - self.ref_width) > self.tolerance or
                abs(d['height'] - self.ref_height) > self.tolerance):
                return False
        return True


class QualityTest:
    """Основной класс сценария тестирования"""
    def __init__(self, image_path):
        self.loader = ImageLoader(image_path)
        self.detector = DefectDetector()
        self.dim_checker = DimensionChecker()
        self.validator = ParameterValidator()
        self.result_image = None

    def run(self):
        image = self.loader.load_image()
        defects = self.detector.detect(image)
        dimensions = self.dim_checker.measure(image)
        is_valid = self.validator.validate(dimensions)

        self.result_image = image.copy()
        for (x, y, w, h) in defects:
            cv2.rectangle(self.result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

        color = (0, 255, 0) if is_valid else (0, 0, 255)
        cv2.putText(self.result_image, "PASS" if is_valid else "FAIL", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        return {
            "defects": defects,
            "dimensions": dimensions,
            "is_valid": is_valid
        }

    def show_result(self):
        if self.result_image is not None:
            cv2.imshow("Inspection Result", self.result_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    test = QualityTest("img_pass.png")
    result = test.run()
    print("Результаты теста:", result)
    test.show_result()