<html>
<body>
<!--StartFragment--><html><head></head><body><h1>5. Model Optimization and Pre-trained Models</h1>
<h2>5.1 Underfitting and Overfitting</h2>
<p>In deep learning training, two main problems that often arise are underfitting and overfitting.</p>
<h3>Underfitting</h3>
<p><strong>Underfitting</strong> occurs when the model is too simple so it fails to learn important patterns in the data.</p>
<p><strong>Common Causes:</strong></p>
<ul>
<li>Architecture is too shallow</li>
<li>Too few epochs</li>
<li>Learning rate too high</li>
<li>Insufficient model capacity</li>
</ul>
<p><strong>Symptoms:</strong></p>
<ul>
<li>Low training accuracy</li>
<li>Low validation accuracy</li>
<li>Both training and validation loss remain high</li>
<li>Model cannot capture data patterns</li>
</ul>
<p><strong>Solutions:</strong></p>
<ul>
<li>Add model complexity (more layers, more filters)</li>
<li>Increase number of epochs</li>
<li>Lower learning rate</li>
<li>Improve data representation</li>
<li>Use more powerful architecture</li>
</ul>
<h3>Overfitting</h3>
<p><strong>Overfitting</strong> occurs when the model focuses too much on training data until it memorizes unimportant details. As a result, performance on test data decreases.</p>
<p><strong>Common Causes:</strong></p>
<ul>
<li>Model too complex</li>
<li>Too little data</li>
<li>Training for too many epochs</li>
<li>No regularization</li>
</ul>
<p><strong>Symptoms:</strong></p>
<ul>
<li>High training accuracy</li>
<li>Low validation accuracy</li>
<li>Large gap between training and validation performance</li>
<li>Model performs well on training but poorly on new data</li>
</ul>
<p><strong>Solutions:</strong></p>
<ul>
<li>Data augmentation</li>
<li>Dropout layers</li>
<li>Early stopping</li>
<li>Reduce model complexity</li>
<li>L1/L2 regularization</li>
<li>Get more training data</li>
</ul>
<h3>Visualization</h3>
<pre><code>Performance

High │     Overfitting
     │         ╱
     │        ╱  Training
     │       ╱
     │      ╱────── Validation
     │     ╱
     │ Good Fit
     │   ╱───────
     │  ╱
     │ ╱  Underfitting
Low  │╱___________
     └──────────────────────&gt; Epochs
</code></pre>
<h2>5.2 Regularization</h2>
<p>Regularization aims to reduce model complexity so it doesn't easily overfit. The commonly used techniques are:</p>
<h3>L1 and L2 Regularization</h3>
<p>Add penalty to large weights to make model more stable when learning.</p>
<p><strong>L1 Regularization (Lasso):</strong></p>
<ul>
<li>Penalty: sum of absolute values of weights</li>
<li>Can force some weights to exactly zero</li>
<li>Performs feature selection</li>
<li>Creates sparse models</li>
</ul>
<p><strong>L2 Regularization (Ridge):</strong></p>
<ul>
<li>Penalty: sum of squared weights</li>
<li>Keeps all features but with smaller weights</li>
<li>Most commonly used in neural networks</li>
<li>Prevents weights from becoming too large</li>
</ul>
<pre><code class="language-python">from tensorflow.keras import regularizers

# L2 regularization
layers.Dense(512, activation='relu', 
             kernel_regularizer=regularizers.l2(0.01))

# L1 regularization
layers.Dense(512, activation='relu',
             kernel_regularizer=regularizers.l1(0.01))

# L1 + L2 (ElasticNet)
layers.Dense(512, activation='relu',
             kernel_regularizer=regularizers.l1_l2(l1=0.01, l2=0.01))
</code></pre>
<h3>Dropout</h3>
<p><strong>Dropout</strong> is very popular because it randomly deactivates some neurons during training, so the model learns more general representations and doesn't depend on certain patterns.</p>
<pre><code class="language-python"># Apply dropout after dense layers
layers.Dense(512, activation='relu'),
layers.Dropout(0.5),  # Drop 50% of neurons
layers.Dense(256, activation='relu'),
layers.Dropout(0.3),  # Drop 30% of neurons
</code></pre>
<h3>Early Stopping</h3>
<p>Stop training when validation performance stops improving.</p>
<pre><code class="language-python">from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,           # Stop after 10 epochs with no improvement
    restore_best_weights=True  # Restore best model
)

model.fit(X_train, y_train, 
          validation_data=(X_val, y_val),
          callbacks=[early_stop])
</code></pre>
<h2>5.3 Hyperparameter Tuning</h2>
<p>Hyperparameter tuning is the process of determining important parameters before training, such as:</p>
<h3>Key Hyperparameters</h3>

Hyperparameter | Description | Typical Values
-- | -- | --
Learning Rate | How fast model learns | 0.0001 - 0.1
Batch Size | Number of samples per iteration | 16, 32, 64, 128
Number of Epochs | Training iterations | 10 - 200+
Number of Filters | Filters per conv layer | 32, 64, 128, 256
Kernel Size | Size of convolution filter | 3x3, 5x5, 7x7
Dropout Rate | Fraction of neurons to drop | 0.2 - 0.7
Optimizer | Training algorithm | Adam, SGD, RMSprop


<h3>Tuning Methods</h3>
<p><strong>1. Manual Tuning</strong></p>
<ul>
<li>Try different values manually</li>
<li>Based on experience and intuition</li>
<li>Time-consuming but gives deep understanding</li>
</ul>
<p><strong>2. Grid Search</strong></p>
<ul>
<li>Try all combinations of parameters</li>
<li>Exhaustive but expensive</li>
<li>Good for small parameter spaces</li>
</ul>
<pre><code class="language-python">from sklearn.model_selection import GridSearchCV

param_grid = {
    'batch_size': [16, 32, 64],
    'epochs': [10, 20, 30],
    'learning_rate': [0.001, 0.01, 0.1]
}
</code></pre>
<p><strong>3. Random Search</strong></p>
<ul>
<li>Randomly sample parameter combinations</li>
<li>More efficient than grid search</li>
<li>Can cover larger parameter space</li>
</ul>
<p><strong>4. Bayesian Optimization</strong></p>
<ul>
<li>Uses probabilistic model</li>
<li>More efficient than random search</li>
<li>Popular tools: Optuna, Hyperopt</li>
</ul>
<h2>5.4 Pre-trained Models and Transfer Learning</h2>
<h3>Pre-trained Models</h3>
<p>Pre-trained models are models that have been previously trained using very large datasets and generally have the ability to recognize visual patterns broadly.</p>
<p><strong>Popular Pre-trained Models:</strong></p>
<ul>
<li><strong>VGG16/VGG19</strong>: Very deep networks, excellent for feature extraction</li>
<li><strong>ResNet50/ResNet101</strong>: Uses residual connections, very deep (50-152 layers)</li>
<li><strong>MobileNet/MobileNetV2</strong>: Lightweight, optimized for mobile devices</li>
<li><strong>EfficientNet</strong>: State-of-the-art accuracy with fewer parameters</li>
<li><strong>Inception</strong>: Multi-scale feature extraction</li>
</ul>
<p><strong>Common Training Dataset:</strong></p>
<ul>
<li><strong>ImageNet</strong>: 14 million images, 1000 classes</li>
<li>Contains diverse objects, scenes, and concepts</li>
<li>Models learn general visual features</li>
</ul>
<h3>Transfer Learning</h3>
<p>Transfer learning is a technique of utilizing pre-trained models to solve new tasks with similar characteristics.</p>
<p><strong>How it Works:</strong></p>
<ol>
<li>Load pre-trained model</li>
<li>Remove final classification layers</li>
<li>Add new layers for your specific task</li>
<li>Freeze early layers (feature extractors)</li>
<li>Train only new layers or fine-tune entire model</li>
</ol>
<h3>Implementation Example</h3>
<pre><code class="language-python">from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

# Load pre-trained MobileNetV2
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,  # Exclude classification layers
    weights='imagenet'  # Use ImageNet weights
)

# Freeze base model
base_model.trainable = False

# Build new model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(train_data, validation_data=val_data, epochs=10)
</code></pre>
<h3>Fine-tuning Strategy</h3>
<p>After initial training, you can unfreeze some layers:</p>
<pre><code class="language-python"># Unfreeze base model
base_model.trainable = True

# Freeze early layers, train only later layers
for layer in base_model.layers[:100]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),  # Much lower LR
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Continue training
model.fit(train_data, validation_data=val_data, epochs=10)
</code></pre>
<h3>Why Transfer Learning Works</h3>
<ol>
<li><strong>Pre-trained features</strong>: Early layers learn general features (edges, textures, colors)</li>
<li><strong>Reduced training time</strong>: No need to train from scratch</li>
<li><strong>Better with small datasets</strong>: Leverages knowledge from large datasets</li>
<li><strong>Higher accuracy</strong>: Often outperforms training from scratch</li>
<li><strong>Less computational resources</strong>: Requires less GPU time and memory</li>
</ol>
<h3>When to Use Transfer Learning</h3>
<p><strong>Use Transfer Learning When:</strong></p>
<ul>
<li>Limited training data (&lt; 10,000 images)</li>
<li>Limited computational resources</li>
<li>New task similar to pre-training task</li>
<li>Need quick prototyping</li>
<li>High accuracy is critical</li>
</ul>
<p><strong>Train from Scratch When:</strong></p>
<ul>
<li>Very different domain (e.g., medical images, satellite imagery)</li>
<li>Very large dataset available</li>
<li>Unlimited computational resources</li>
<li>Specific architecture requirements</li>
</ul>
<hr>


