import cv2
import numpy as np
import tensorflow as tf


model = tf.keras.models.load_model("C:/Users/User/Desktop/GTSRB/transformer_model.keras")  

class_names = [
    'class_0', 'class_1', 'class_2', 'class_3', 'class_4', 'class_5', 'class_6',
    'class_7', 'class_8', 'class_9', 'class_10', 'class_11', 'class_12', 'class_13',
    'class_14', 'class_15', 'class_16', 'class_17', 'class_18', 'class_19', 'class_20',
    'class_21', 'class_22', 'class_23', 'class_24', 'class_25', 'class_26', 'class_27',
    'class_28', 'class_29', 'class_30', 'class_31', 'class_32', 'class_33', 'class_34',
    'class_35', 'class_36', 'class_37', 'class_38', 'class_39', 'class_40', 'class_41',
    'class_42'
]



IMG_SIZE = (224, 224)


cap = cv2.VideoCapture(0)  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

   
    img_resized = cv2.resize(img_rgb, IMG_SIZE)
    img_array = np.expand_dims(img_resized / 255.0, axis=0)  # shape (1,224,224,3)

   
    predictions = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(predictions)]

   
    cv2.putText(frame, f"Prediction: {predicted_class}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)

    
    cv2.imshow('Real-Time Classification', frame)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
