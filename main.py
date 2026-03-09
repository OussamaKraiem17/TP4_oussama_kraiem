import cv2
import numpy as np
import os

class FaceRecognitionPCA:

    def __init__(self, n_components=30):
        self.n_components = n_components
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "default.xml"
        )
        self.mean = None
        self.eigenvectors = None
        self.projections = []
        self.labels = []
 
    def detect_face(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )
        if len(faces) == 0:
            return None
        (x, y, w, h) = max(faces, key=lambda f: f[2]*f[3])
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        return face
  
    def load_dataset(self, dataset_path):
        X = []
        y = []
        for person in os.listdir(dataset_path):
            person_path = os.path.join(dataset_path, person)
            if not os.path.isdir(person_path):
                continue
            for img_name in os.listdir(person_path):
                img_path = os.path.join(person_path, img_name)
                image = cv2.imread(img_path)
                if image is None:
                    continue
                face = self.detect_face(image)
                if face is None:
                    continue
                face_vector = face.flatten()
                X.append(face_vector)
                y.append(person)
        return np.array(X), y

    def compute_pca(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        cov = np.cov(X_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]
        self.eigenvectors = eigenvectors[:, :self.n_components]

    def project(self, face_vector):
        face_centered = face_vector - self.mean
        projection = np.dot(face_centered, self.eigenvectors)
        return projection

    def recognize(self, image_path, threshold=3000):
        image = cv2.imread(image_path)
        face = self.detect_face(image)
        if face is None:
            print("Aucun visage détecté")
            return None
        face_vector = face.flatten()
        test_projection = self.project(face_vector)
        min_dist = float("inf")
        label = None
        for i, train_proj in enumerate(self.projections):
            dist = np.linalg.norm(test_projection - train_proj)
            if dist < min_dist:
                min_dist = dist
                label = self.labels[i]
        if min_dist < threshold:
            decision = "Match"
        else:
            decision = "No Match"

        return label, min_dist, decision, face

if __name__ == "__main__":
    dataset_path = "dataset"
    test_image = "test.jpg"
    model = FaceRecognitionPCA(n_components=30)
    print("Chargement dataset...")
    X, y = model.load_dataset(dataset_path)
    print("Nombre d'images :", len(X))
    print("Calcul PCA...")
    model.compute_pca(X)
    for i in range(len(X)):
        proj = model.project(X[i])
        model.projections.append(proj)
        model.labels.append(y[i])
    print("Test reconnaissance...")
    label, dist, decision, face = model.recognize(test_image)
    print("Identité prédite :", label)
    print("Distance minimale :", dist)
    print("Décision :", decision)
    image = cv2.imread(test_image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = model.face_cascade.detectMultiScale(gray,1.3,5)
    for (x,y,w,h) in faces:
        cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(image,
                    decision + " : " + str(label),
                    (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2)
    cv2.imshow("Resultat Reconnaissance", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()