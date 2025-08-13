import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np

def plot_samples_per_class(dataset, class_names, samples_per_class=5):
    """
    Plots sample images for each class in the dataset.

    Args:
        dataset: tf.data.Dataset, labeled dataset
        class_names: list of class names
        samples_per_class: int, number of samples to show per class
    """
    plt.figure(figsize=(15, len(class_names)))
    for i, class_name in enumerate(class_names):
        class_images = [x for x, y in dataset.unbatch() if y.numpy() == i]
        for j in range(min(samples_per_class, len(class_images))):
            plt.subplot(len(class_names), samples_per_class, i * samples_per_class + j + 1)
            plt.imshow(class_images[j].numpy().astype("uint8"))
            plt.axis("off")
            if j == 0:
                plt.title(class_name)
    plt.tight_layout()
    plt.show()


def plot_class_distribution(dataset, class_names):
    """
    Plots the number of images per class in the dataset.

    Args:
        dataset: tf.data.Dataset, labeled dataset
        class_names: list of class names
    """
    counts = {class_name: 0 for class_name in class_names}
    for _, labels in dataset:
        for l in labels.numpy():
            counts[class_names[l]] += 1

    plt.figure(figsize=(12, 6))
    plt.bar(counts.keys(), counts.values(), color="skyblue")
    plt.xticks(rotation=90)
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.title("Class Distribution")
    plt.show()


def preview_augmentation(dataset, data_augmentation, num_images=5):
    """
    Displays augmented versions of images from the dataset.

    Args:
        dataset: tf.data.Dataset, labeled dataset
        data_augmentation: tf.keras.Sequential, augmentation pipeline
        num_images: int, number of images to preview
    """
    plt.figure(figsize=(15, 5))
    for images, _ in dataset.take(1):
        for i in range(num_images):
            augmented_image = data_augmentation(tf.expand_dims(images[i], axis=0))
            plt.subplot(1, num_images, i + 1)
            plt.imshow(tf.cast(augmented_image[0], tf.uint8))
            plt.axis("off")
    plt.show()


def show_random_images(dataset, num_images=12):
    """
    Display random images from the dataset with their labels.

    Args:
        dataset: tf.data.Dataset
        num_images: int
    """
    class_names = dataset.class_names
    plt.figure(figsize=(10, 10))
    for images, labels in dataset.take(1):
        indices = np.random.choice(range(images.shape[0]), num_images, replace=False)
        for i, idx in enumerate(indices):
            plt.subplot(3, 4, i + 1)
            plt.imshow(images[idx].numpy().astype("uint8"))
            plt.title(class_names[labels[idx]])
            plt.axis("off")
    plt.show()

