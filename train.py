import os
import numpy as np
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Dataset path - update accordingly
dataset_path = 'fruits_dataset'  # Change to your dataset directory

# Data generators with augmentation and validation split
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=16,
    class_mode='sparse',
    subset='training',
    shuffle=True,
    color_mode='rgb'  # Ensures RGB input
)

val_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=16,
    class_mode='sparse',
    subset='validation',
    shuffle=False,
    color_mode='rgb'  # Ensures RGB input
)

# Calculate class weights for imbalanced dataset
train_labels = train_gen.classes
class_counts = Counter(train_labels)
print("Class distribution:", class_counts)

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_labels),
    y=train_labels
)

class_weight_dict = dict(enumerate(class_weights))
print("Class weight dictionary:", class_weight_dict)

# Load MobileNetV2 base model with pretrained ImageNet weights and correct input shape
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Freeze all base model layers initially
for layer in base_model.layers:
    layer.trainable = False

# Add custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(train_gen.class_indices), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile model with initial learning rate
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Callbacks for early stopping and learning rate reduction
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-7)

# Initial training with class weights
initial_epochs = 15
history = model.fit(train_gen, validation_data=val_gen, epochs=initial_epochs,
                    class_weight=class_weight_dict,
                    callbacks=[early_stopping, reduce_lr])

# Unfreeze last 20 layers for fine-tuning
for layer in base_model.layers[-20:]:
    layer.trainable = True

# Recompile model with lower learning rate for fine-tuning
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Continue fine-tuning with class weights
fine_tune_epochs = 20
total_epochs = initial_epochs + fine_tune_epochs

history_fine = model.fit(train_gen, validation_data=val_gen, epochs=total_epochs,
                         initial_epoch=history.epoch[-1] + 1,
                         class_weight=class_weight_dict,
                         callbacks=[early_stopping, reduce_lr])

# Save the trained model
model.save('mobilenetv2_fine_tuned_classifier_with_class_weights.keras')

print("Training complete and model saved.")
print(train_gen.class_indices)

