import numpy as np
import cv2
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from skimage.feature import hog
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Simulate easy-to-learn dummy data with embedded label patterns
def generate_dummy_data(num_samples=1000, num_classes=5):
    X = np.zeros((num_samples, 32, 32, 3), dtype=np.uint8)
    y = np.random.randint(1, num_classes, num_samples)
    for i in range(num_samples):
        label = y[i]
        X[i] += np.full((32, 32, 3), label * 50, dtype=np.uint8)  # base pattern by label
        noise = np.random.randint(0, 10, (32, 32, 3)).astype(np.uint8)
        X[i] += noise  # add light noise
    return X, y

# Preprocessing for SVM with HOG
def extract_hog_features(X):
    features = []
    for img in X:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        fd = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        features.append(fd)
    return np.array(features)

# Create CNN model
def create_cnn(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D(),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Load and prepare data
X, y = generate_dummy_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
y_cat_train = to_categorical(y_train)
y_cat_test = to_categorical(y_test)

# SVM + HOG
print("Training SVM...")
X_hog_train = extract_hog_features(X_train)
X_hog_test = extract_hog_features(X_test)
svm = SVC(kernel='rbf')
svm.fit(X_hog_train, y_train)
svm_preds = svm.predict(X_hog_test)
print("SVM Report:\n", classification_report(y_test, svm_preds))

# CNN
print("Training CNN...")
cnn = create_cnn((32,32,3), num_classes=5)
cnn.fit(X_train / 255.0, y_cat_train, epochs=3, validation_data=(X_test / 255.0, y_cat_test))

# CNN Evaluation
cnn_eval = cnn.evaluate(X_test / 255.0, y_cat_test)
print(f"CNN Accuracy: {cnn_eval[1]*100:.2f}%")
