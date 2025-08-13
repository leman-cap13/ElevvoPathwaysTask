import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from custom_model import create_custom_model
from pretrained_model import create_pretrained_model
from error_analysis import analyze_errors
from config import *
import matplotlib.pyplot as plt

# Load dataset
train_data = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

valid_data = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_data.class_names

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(LR, decay_steps=100, decay_rate=0.9, staircase=True)

# Train custom model
model = create_custom_model(img_size=IMG_SIZE, num_classes=len(class_names))
model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=lr_schedule), metrics=['accuracy'])
history = model.fit(train_data, validation_data=valid_data, epochs=EPOCHS, callbacks=[early_stopping])


analyze_errors(model, valid_data, class_names)

# Train pretrained model
pretrained = create_pretrained_model(img_size=IMG_SIZE, num_classes=len(class_names))
pretrained.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=lr_schedule), metrics=['accuracy'])
history_pre = pretrained.fit(train_data, validation_data=valid_data, epochs=EPOCHS, callbacks=[early_stopping])


analyze_errors(pretrained, valid_data, class_names)




plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], 'b-', label='Custom Train Acc')
plt.plot(history.history['val_accuracy'], 'b--', label='Custom Val Acc')
plt.plot(history_pre.history['accuracy'], 'r-', label='Pretrained Train Acc')
plt.plot(history_pre.history['val_accuracy'], 'r--', label='Pretrained Val Acc')
plt.title("Training & Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], 'b-', label='Custom Train Loss')
plt.plot(history.history['val_loss'], 'b--', label='Custom Val Loss')
plt.plot(history_pre.history['loss'], 'r-', label='Pretrained Train Loss')
plt.plot(history_pre.history['val_loss'], 'r--', label='Pretrained Val Loss')
plt.title("Training & Validation Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.show()

