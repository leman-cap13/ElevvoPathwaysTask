import tensorflow as tf

def create_pretrained_model(img_size=(224,224), num_classes=43, trainable_layers=100):
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.1, 0.1)
    ])
    
    inputs = tf.keras.layers.Input(shape=(*img_size,3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    x = data_augmentation(x)
    x = tf.keras.applications.xception.preprocess_input(x)
    
    base_model = tf.keras.applications.Xception(include_top=False, weights='imagenet', input_tensor=x)
    
    base_model.trainable = True
    for layer in base_model.layers[:trainable_layers]:
        layer.trainable = False
    
    avg = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = tf.keras.layers.Dense(256, activation='relu', kernel_initializer='he_normal')(avg)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(128, activation='relu', kernel_initializer='he_normal')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model
