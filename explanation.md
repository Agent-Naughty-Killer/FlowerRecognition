\# 🌸 Flower Recognition Project — Explanation (Viva Guide)



\---



\# 1. 📌 Introduction



This project is a \*\*Deep Learning-based image classification system\*\* that identifies the type of flower from an input image.



The system takes an image uploaded by the user and predicts the flower category using a trained Convolutional Neural Network (CNN). It also provides a visual explanation of the prediction using Grad-CAM.



\---



\# 2. 🎯 Objective



The main objectives of this project are:



\* To build an accurate image classification model

\* To use transfer learning for efficient training

\* To deploy the model using a user-friendly interface

\* To provide explainability using Grad-CAM



\---



\# 3. 📂 Dataset



Dataset used: Kaggle Flowers Recognition Dataset



It contains 5 classes:



\* Daisy

\* Dandelion

\* Rose

\* Sunflower

\* Tulip



Each class contains multiple labeled images used for training and validation.



\---



\# 4. 🧠 Technologies Used



\* Python

\* TensorFlow / Keras

\* EfficientNetB0 (Pre-trained model)

\* Streamlit (User Interface)

\* OpenCV (Image processing)

\* NumPy



\---



\# 5. ⚙️ Project Workflow



The complete pipeline of the project is:



Dataset → Preprocessing → Model Training → Model Saving → Streamlit UI → Prediction → Grad-CAM Visualization



\---



\# 6. 🔍 Detailed Working



\---



\## 6.1 Data Preprocessing



Images are resized to 224×224 pixels.



Preprocessing steps include:



\* Normalization using EfficientNet preprocessing

\* Data augmentation:



&#x20; \* Horizontal flip

&#x20; \* Zoom

&#x20; \* Shift



Purpose:



\* Improve model generalization

\* Prevent overfitting



\---



\## 6.2 Model Architecture



We use \*\*EfficientNetB0\*\*, a pre-trained deep learning model trained on ImageNet.



\### Why EfficientNet?



\* High accuracy

\* Fewer parameters

\* Optimized performance



\---



\### Transfer Learning



Instead of training from scratch:



\* Pre-trained layers are frozen

\* Custom layers are added for classification



\---



\### Final Layers



\* Global Average Pooling

\* Dense (128 neurons, ReLU activation)

\* Dense (5 neurons, Softmax activation)



\---



\## 6.3 Training Process



\* Optimizer: Adam

\* Loss Function: Categorical Crossentropy

\* Metric: Accuracy



The model is trained for multiple epochs using GPU acceleration.



\---



\### Callbacks Used



\* EarlyStopping → stops training if no improvement

\* ModelCheckpoint → saves best model

\* ReduceLROnPlateau → reduces learning rate



\---



\## 6.4 Model Saving



The trained model is saved as:



flower\_model.h5



This file is later used for predictions.



\---



\## 6.5 Prediction Process



Steps:



1\. Upload image

2\. Resize and preprocess image

3\. Pass image to model

4\. Model outputs probabilities

5\. Top-3 predictions are selected



\---



\### Top-3 Output Example



1\. Rose — 92%

2\. Tulip — 5%

3\. Daisy — 3%



This shows model confidence distribution.



\---



\## 6.6 Grad-CAM (Explainability)



Grad-CAM is used to visualize which part of the image influenced the prediction.



\---



\### How it works:



1\. Takes last convolutional layer

2\. Computes gradients of predicted class

3\. Generates heatmap

4\. Overlays heatmap on image



\---



\### Output Interpretation:



\* Red → Important region

\* Blue → Less important



\---



\### Importance:



\* Improves transparency

\* Makes model decisions understandable



\---



\## 6.7 User Interface (Streamlit)



Streamlit is used to create a simple web interface.



Features:



\* Upload image

\* Display prediction

\* Show top-3 results

\* Display Grad-CAM heatmap



\---



\# 7. ⚡ GPU Acceleration



The model training uses GPU (if available) for faster computation.



GPU advantages:



\* Parallel processing

\* Faster matrix operations

\* Reduced training time



\---



\# 8. 📊 Performance



\* Accuracy: \~85% to 95%

\* Performance depends on training epochs and dataset



\---



\# 9. ❓ Viva Questions \& Answers



\---



\### Q1: What is Transfer Learning?



Using a pre-trained model and adapting it to a new problem.



\---



\### Q2: Why EfficientNet?



It provides better accuracy with fewer parameters and is computationally efficient.



\---



\### Q3: What is Softmax?



A function that converts outputs into probabilities.



\---



\### Q4: What is Overfitting?



When the model performs well on training data but poorly on new data.



\---



\### Q5: How did you prevent overfitting?



\* Data augmentation

\* Early stopping



\---



\### Q6: What is Grad-CAM?



A technique to visualize important regions in an image used for prediction.



\---



\### Q7: Why Streamlit?



It allows fast and simple deployment without frontend coding.



\---



\### Q8: CPU vs GPU?



CPU is slower and sequential, GPU is faster and parallel.



\---



\# 10. 🚀 Future Improvements



\* Add more flower classes

\* Improve accuracy with more data

\* Deploy online

\* Add mobile support

\* Add real-time webcam detection



\---



\# 11. 🧾 Conclusion



This project demonstrates:



\* Deep Learning using CNN

\* Transfer Learning with EfficientNet

\* Model deployment using Streamlit

\* Explainable AI using Grad-CAM



\---



\# ✅ Final Summary (Important for Viva)



We built a flower classification system using EfficientNet with transfer learning, deployed it using Streamlit, and added Grad-CAM to visually explain model predictions.



\---



