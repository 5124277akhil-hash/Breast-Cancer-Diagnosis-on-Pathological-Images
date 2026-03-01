from tkinter import *
from tkinter import filedialog
import os
import cv2
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from keras.applications import ResNet50, ResNet101, VGG16, InceptionV3
from keras.models import Sequential, load_model
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.callbacks import ModelCheckpoint
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------------- GUI SETUP ----------------
main = Tk()
main.title("Breast Cancer Diagnosis - CNN Transfer Learning")
main.geometry("1300x700")
main.config(bg="OliveDrab2")

labels = ['Normal', 'Cancer']
INPUT_SIZE = 224

os.makedirs("model", exist_ok=True)

text = Text(main, height=25, width=140, font=('times', 12, 'bold'))
text.place(x=10, y=250)

# Global variables
filename = None
vgg_classifier = None

# ---------------- FUNCTIONS ----------------
def upload():
    global filename
    filename = filedialog.askdirectory()
    text.delete('1.0', END)
    text.insert(END, f"Dataset loaded from: {filename}\n")

def preprocess():
    global X_train, X_test, y_train, y_test

    if filename is None:
        text.insert(END, "❌ Please upload dataset first\n")
        return

    X, Y = [], []

    for root, _, files in os.walk(filename):
        for file in files:
            label = 1 if os.path.basename(root).lower() == "cancer" else 0
            img_path = os.path.join(root, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
            X.append(img)
            Y.append(label)

    X = np.array(X, dtype='float32') / 255.0
    Y = to_categorical(Y, 2)

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    text.insert(END, f"Dataset split: {X_train.shape[0]} Train / {X_test.shape[0]} Test\n")

def calculate_metrics(name, preds, testY):
    a = accuracy_score(testY, preds) * 100
    p = precision_score(testY, preds, average='macro') * 100
    r = recall_score(testY, preds, average='macro') * 100
    f = f1_score(testY, preds, average='macro') * 100
    cm = confusion_matrix(testY, preds)

    text.insert(END, f"{name} -> Accuracy: {a:.2f}% | Precision: {p:.2f}% | Recall: {r:.2f}% | F1: {f:.2f}%\n")

    sns.heatmap(cm, annot=True, fmt='g', cmap="viridis",
                xticklabels=labels, yticklabels=labels)
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

def train_model(name, base_model, model_path):
    global vgg_classifier

    if os.path.exists(model_path):
        model = load_model(model_path)
    else:
        base = base_model(
            include_top=False,
            weights='imagenet',
            input_shape=(INPUT_SIZE, INPUT_SIZE, 3)
        )

        for layer in base.layers:
            layer.trainable = False

        model = Sequential([
            base,
            Conv2D(32, (1, 1), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(256, activation='relu'),
            Dense(2, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        checkpoint = ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )

        model.fit(
            X_train, y_train,
            epochs=10,
            batch_size=32,
            validation_data=(X_test, y_test),
            callbacks=[checkpoint]
        )

    preds = np.argmax(model.predict(X_test), axis=1)
    testY = np.argmax(y_test, axis=1)

    if name == "VGG16":
        vgg_classifier = model

    calculate_metrics(name, preds, testY)

def predict_image():
    if vgg_classifier is None:
        text.insert(END, "❌ Train VGG16 model first\n")
        return

    file = filedialog.askopenfilename()
    img = cv2.imread(file)

    img_resized = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img_norm = img_resized.astype('float32') / 255.0
    img_input = np.reshape(img_norm, (1, INPUT_SIZE, INPUT_SIZE, 3))

    pred = np.argmax(vgg_classifier.predict(img_input))
    label = labels[pred]

    display = cv2.resize(img, (600, 400))
    cv2.putText(display, f"Prediction: {label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Cancer Prediction", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ---------------- BUTTONS ----------------
Button(main, text="Upload Dataset", command=upload, width=20).place(x=50, y=100)
Button(main, text="Preprocess", command=preprocess, width=20).place(x=250, y=100)

Button(main, text="Train ResNet50",
       command=lambda: train_model("ResNet50", ResNet50, "model/resnet50.h5"),
       width=20).place(x=450, y=100)

Button(main, text="Train ResNet101",
       command=lambda: train_model("ResNet101", ResNet101, "model/resnet101.h5"),
       width=20).place(x=50, y=150)

Button(main, text="Train VGG16",
       command=lambda: train_model("VGG16", VGG16, "model/vgg16.h5"),
       width=20).place(x=250, y=150)

Button(main, text="Train InceptionV3",
       command=lambda: train_model("InceptionV3", InceptionV3, "model/inceptionv3.h5"),
       width=20).place(x=450, y=150)

Button(main, text="Predict Cancer", command=predict_image, width=20).place(x=650, y=150)

main.mainloop()