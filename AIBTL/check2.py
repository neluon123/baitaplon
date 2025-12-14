import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
from PIL import ImageTk, Image
import matplotlib.pyplot as plt

import numpy as np
import pickle
import cv2

threshold = 0.9

# ====== CỬA SỔ CHÍNH ======
root = tk.Tk()
root.title("Traffic Sign Classification")
root.geometry("1000x600")
root.minsize(900, 550)
root.configure(background="#f4f6fb")  # nền tổng thể sáng, trung tính

# ====== STYLE CHUNG (ttk) ======
style = ttk.Style()
style.theme_use("clam")

style.configure(
    "Title.TLabel",
    background="#111827",
    foreground="white",
    font=("Segoe UI", 22, "bold"),
)

style.configure(
    "SectionTitle.TLabel",
    background="#e5edf5",
    foreground="#111827",
    font=("Segoe UI", 12, "bold"),
)

style.configure(
    "Primary.TButton",
    background="#2563eb",
    foreground="white",
    font=("Segoe UI", 11, "bold"),
    padding=(16, 8),
    borderwidth=0,
)
style.map(
    "Primary.TButton",
    background=[("active", "#1d4ed8"), ("disabled", "#9ca3af")],
)

style.configure(
    "Secondary.TButton",
    background="#111827",
    foreground="white",
    font=("Segoe UI", 11, "bold"),
    padding=(16, 8),
    borderwidth=0,
)
style.map(
    "Secondary.TButton",
    background=[("active", "#374151")],
)

style.configure(
    "Result.TLabel",
    background="#e5edf5",
    foreground="#111827",
    font=("Segoe UI", 14, "bold"),
)

style.configure(
    "Hint.TLabel",
    background="#e5edf5",
    foreground="#4b5563",
    font=("Segoe UI", 10),
)

# ---- Khung bố cục chính ----
top_frame = tk.Frame(root, bg="#111827")
top_frame.pack(fill="x")

content_frame = tk.Frame(root, bg="#f4f6fb")
content_frame.pack(expand=True, fill="both", padx=20, pady=15)

bottom_frame = tk.Frame(root, bg="#f4f6fb")
bottom_frame.pack(fill="x", pady=(0, 15))

# Chia content thành 2 cột: trái (ảnh), phải (kết quả)
left_frame = tk.Frame(content_frame, bg="#ffffff", bd=0, relief="flat")
right_frame = tk.Frame(content_frame, bg="#e5edf5", bd=0, relief="flat")

left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
right_frame.grid(row=0, column=1, sticky="nsew", padx=(12, 0))

content_frame.grid_columnconfigure(0, weight=1)
content_frame.grid_columnconfigure(1, weight=1)
content_frame.grid_rowconfigure(0, weight=1)

# ====== TIÊU ĐỀ ======
heading = ttk.Label(
    top_frame,
    text="NHẬN DẠNG BIỂN BÁO GIAO THÔNG",
    style="Title.TLabel",
    anchor="center",
)
heading.pack(fill="x", pady=10)

sub_heading = tk.Label(
    top_frame,
    text="Upload ảnh biển báo và hệ thống sẽ tự động dự đoán loại biển.",
    bg="#111827",
    fg="#9ca3af",
    font=("Segoe UI", 10),
)
sub_heading.pack(pady=(0, 10))

# ====== VÙNG ẢNH & KẾT QUẢ ======
preview_title = ttk.Label(
    left_frame,
    text="ẢNH BIỂN BÁO",
    style="SectionTitle.TLabel",
    anchor="w",
)
preview_title.pack(fill="x", pady=(12, 6), padx=12)

image_container = tk.Frame(
    left_frame,
    bg="#ffffff",
    bd=1,
    relief="solid",
)
image_container.pack(expand=True, fill="both", padx=12, pady=(0, 16))

sign_image = tk.Label(
    image_container,
    bg="#ffffff",
)
sign_image.pack(expand=True)

result_title = ttk.Label(
    right_frame,
    text="KẾT QUẢ NHẬN DẠNG",
    style="SectionTitle.TLabel",
    anchor="w",
)
result_title.pack(fill="x", pady=(12, 6), padx=12)

result_box = tk.Frame(
    right_frame,
    bg="#e5edf5",
    bd=1,
    relief="solid",
)
result_box.pack(fill="x", padx=12, pady=(0, 10))

label = ttk.Label(
    result_box,
    text="Chưa có kết quả",
    style="Result.TLabel",
    anchor="center",
    wraplength=360,
)
label.pack(padx=12, pady=16)

info_label = ttk.Label(
    right_frame,
    text="Bước 1: Chọn một ảnh biển báo.\nBước 2: Bấm \"Nhận Dạng Nào\" để hệ thống dự đoán.",
    style="Hint.TLabel",
    anchor="center",
)
info_label.pack(padx=12)

# ====== IMPORT MODEL ======
pickle_in = open("model_trained.p", "rb")  # rb = READ BYTE
model = pickle.load(pickle_in)

current_file_path = None  # lưu đường dẫn ảnh đang chọn


def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def equalize(img):
    return cv2.equalizeHist(img)


def preprocessing(img):
    img = grayscale(img)
    img = equalize(img)
    img = img / 255
    return img


def getCalssName(classNo):
    if classNo == 0:
        return "Speed Limit 20 km/h"
    elif classNo == 1:
        return "Speed Limit 30 km/h"
    elif classNo == 2:
        return "Speed Limit 50 km/h"
    elif classNo == 3:
        return "Speed Limit 60 km/h"
    elif classNo == 4:
        return "Speed Limit 70 km/h"
    elif classNo == 5:
        return "Speed Limit 80 km/h"
    elif classNo == 6:
        return "End of Speed Limit 80 km/h"
    elif classNo == 7:
        return "Speed Limit 100 km/h"
    elif classNo == 8:
        return "Speed Limit 120 km/h"
    elif classNo == 9:
        return "No passing"
    elif classNo == 10:
        return "No passing for vechiles over 3.5 metric tons"
    elif classNo == 11:
        return "Right-of-way at the next intersection"
    elif classNo == 12:
        return "Priority road"
    elif classNo == 13:
        return "Yield"
    elif classNo == 14:
        return "Stop"
    elif classNo == 15:
        return "No vechiles"
    elif classNo == 16:
        return "Vechiles over 3.5 metric tons prohibited"
    elif classNo == 17:
        return "No entry"
    elif classNo == 18:
        return "General caution"
    elif classNo == 19:
        return "Dangerous curve to the left"
    elif classNo == 20:
        return "Dangerous curve to the right"
    elif classNo == 21:
        return "Double curve"
    elif classNo == 22:
        return "Bumpy road"
    elif classNo == 23:
        return "Slippery road"
    elif classNo == 24:
        return "Road narrows on the right"
    elif classNo == 25:
        return "Road work"
    elif classNo == 26:
        return "Traffic signals"
    elif classNo == 27:
        return "Pedestrians"
    elif classNo == 28:
        return "Children crossing"
    elif classNo == 29:
        return "Bicycles crossing"
    elif classNo == 30:
        return "Beware of ice/snow"
    elif classNo == 31:
        return "Wild animals crossing"
    elif classNo == 32:
        return "End of all speed and passing limits"
    elif classNo == 33:
        return "Turn right ahead"
    elif classNo == 34:
        return "Turn left ahead"
    elif classNo == 35:
        return "Ahead only"
    elif classNo == 36:
        return "Go straight or right"
    elif classNo == 37:
        return "Go straight or left"
    elif classNo == 38:
        return "Keep right"
    elif classNo == 39:
        return "Keep left"
    elif classNo == 40:
        return "Roundabout mandatory"
    elif classNo == 41:
        return "End of no passing"
    elif classNo == 42:
        return "End of no passing by vechiles over 3.5 metric tons"


def getContours(img, imgContour, img2):
    contours, hierarchy = cv2.findContours(
        img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    cropped_rectangles = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 1000:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            x, y, w, h = cv2.boundingRect(approx)
            cv2.rectangle(
                imgContour, (x, y), (x + w, y + h), (0, 255, 0), 5
            )

            cropped_rectangle = img2[y : y + h, x : x + w]
            cropped_rectangles.append(cropped_rectangle)
    return cropped_rectangles


def classify():
    global current_file_path
    if not current_file_path:
        label.configure(
            text="Bạn chưa chọn ảnh nào!", foreground="#b91c1c"
        )
        return

    file_path = current_file_path

    img = cv2.imread(file_path)
    img3 = img.copy()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    imgContour = img.copy()
    imgBlur = cv2.GaussianBlur(img, (7, 7), 1)
    imgGray = cv2.cvtColor(imgBlur, cv2.COLOR_BGR2GRAY)
    imgCanny = cv2.Canny(imgGray, 200, 200)
    kernel = np.ones((5, 5))
    imgDil = cv2.dilate(imgCanny, kernel, iterations=1)

    cropped_rectangles = getContours(imgDil, imgContour, img_rgb)

    check = 0

    if len(cropped_rectangles) != 0:
        probs = []
        for cropped_rect in cropped_rectangles:
            img2 = np.asarray(cropped_rect)
            img2 = cv2.resize(img2, (32, 32))
            img2 = preprocessing(img2)
            img2 = img2.reshape(1, 32, 32, 1)

            predictions = model.predict(img2)
            probabilityValue = np.amax(predictions)
            probs.append(probabilityValue)
            if probabilityValue > threshold:
                check += 1

        if check != 0:
            plt.figure()
            idx_subplot = 1
            first_label = None
            for cropped_rect, prob in zip(cropped_rectangles, probs):
                img2 = np.asarray(cropped_rect)
                img2 = cv2.resize(img2, (32, 32))
                img2 = preprocessing(img2)
                img2 = img2.reshape(1, 32, 32, 1)

                predictions = model.predict(img2)
                classIndex = np.argmax(predictions)
                probabilityValue = np.amax(predictions)

                if probabilityValue > threshold:
                    plt.subplot(1, check, idx_subplot)
                    idx_subplot += 1
                    plt.imshow(cropped_rect)
                    plt.title(getCalssName(classIndex))
                    plt.axis("off")

                    if first_label is None:
                        first_label = getCalssName(classIndex)

            if first_label:
                label.configure(
                    foreground="#111827",
                    text=first_label,
                )
            plt.show()
        else:
            # Không vùng nào đủ threshold => thử cả ảnh
            img3 = np.asarray(img3)
            img3 = cv2.resize(img3, (32, 32))
            img3 = preprocessing(img3)
            img3 = img3.reshape(1, 32, 32, 1)

            predictions = model.predict(img3)
            classIndex = np.argmax(predictions)
            probabilityValue = np.amax(predictions)

            if probabilityValue > threshold:
                label.configure(
                    foreground="#111827",
                    text=getCalssName(classIndex),
                )
    else:
        # Không tìm được contour nào => dùng cả ảnh
        img3 = np.asarray(img3)
        img3 = cv2.resize(img3, (32, 32))
        img3 = preprocessing(img3)
        img3 = img3.reshape(1, 32, 32, 1)

        predictions = model.predict(img3)
        classIndex = np.argmax(predictions)
        probabilityValue = np.amax(predictions)

        if probabilityValue > threshold:
            label.configure(
                foreground="#111827", text=getCalssName(classIndex)
            )


def upload_image():
    global current_file_path
    try:
        file_path = filedialog.askopenfilename()
        if not file_path:
            return

        current_file_path = file_path

        uploaded = Image.open(file_path)
        new_size = (360, 360)
        test = uploaded.resize(new_size)

        im = ImageTk.PhotoImage(test)
        sign_image.configure(image=im)
        sign_image.image = im

        label.configure(
            text="Bấm \"Nhận Dạng Nào\" để dự đoán.",
            foreground="#4b5563",
        )
        classify_btn.config(state="normal")  # bật nút
    except Exception as e:
        print("Error loading image:", e)
        label.configure(
            text="Không thể mở ảnh, thử lại nhé!",
            foreground="#b91c1c",
        )


# ====== NÚT BẤM DƯỚI CÙNG ======
upload_btn = ttk.Button(
    bottom_frame,
    text="Đưa Biển Báo Cho Tui",
    command=upload_image,
    style="Secondary.TButton",
)
upload_btn.pack(side="left", padx=(40, 10), pady=5)

classify_btn = ttk.Button(
    bottom_frame,
    text="Nhận Dạng Nào",
    command=classify,
    style="Primary.TButton",
    state="disabled",  # ban đầu chưa chọn ảnh nên disable
)
classify_btn.pack(side="right", padx=(10, 40), pady=5)

# ====== CHẠY APP ======
root.mainloop()
