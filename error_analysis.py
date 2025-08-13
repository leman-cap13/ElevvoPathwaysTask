import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

def analyze_errors(model, dataset, class_names, num_images=12):
   
    preds = model.predict(dataset)
    pred_labels = np.argmax(preds, axis=1)
    true_labels = np.concatenate([y for x, y in dataset], axis=0)
    
    
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.show()
    
    
    print(classification_report(true_labels, pred_labels, target_names=class_names))
    
    
    mis_idx = np.where(pred_labels != true_labels)[0]
    plt.figure(figsize=(15,10))
    unbatched = list(dataset.unbatch())
    for i, idx in enumerate(mis_idx[:num_images]):
        image, label = unbatched[idx]
        plt.subplot(3, 4, i+1)
        plt.imshow(image.numpy().astype("uint8"))
        plt.title(f"True: {class_names[label]}, Pred: {class_names[pred_labels[idx]]}")
        plt.axis("off")
    plt.show()
