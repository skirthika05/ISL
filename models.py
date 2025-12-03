import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# --- UTILITY: Function to get the number of classes DYNAMICALLY ---
def get_num_actions():
    """Dynamically returns the number of sign language classes."""
    try:
        # Assumes keypoint_data has a folder for each sign (class)
        # This fixes the hardcoded length issue that caused 0.0 accuracy
        return len(os.listdir('keypoint_data'))
    except FileNotFoundError:
        return 0 
        
# --- PATCH CLASS: Fixes 'time_major' loading error for Keras compatibility ---
class PatchedLSTM(tf.keras.layers.LSTM):
    def __init__(self, **kwargs):
        # Remove the problematic 'time_major' argument before passing to the parent class
        kwargs.pop('time_major', None) 
        super().__init__(**kwargs)

# --- MODEL DEFINITIONS (ALL NOW TAKE num_actions) ---

def lstm_v3(device_name, num_actions): 
    if num_actions == 0:
        raise ValueError("Cannot build model: num_actions is 0. Run keypoint_extraction.py first.")
        
    # 
    with tf.device(device_name):
        model = Sequential(name='lstm_v3_sequence')
        # LSTM Layers with Dropout (Regularization added for stability)
        model.add(LSTM(64, return_sequences=True, input_shape=(30, 150), name='lstm_1', activation='relu'))
        model.add(Dropout(0.2, name='dropout_1')) 
        model.add(LSTM(256, return_sequences=True, name='lstm_2', activation='relu'))
        model.add(LSTM(128, return_sequences=False, name='lstm_3', activation='relu'))
        model.add(Dropout(0.2, name='dropout_2'))
        
        # Dense Layers
        model.add(Dense(1024, activation='relu', name='dense_1'))
        model.add(Dense(512, activation='relu', name='dense_2'))
        model.add(Dense(128, activation='relu', name='dense_3'))
        model.add(Dense(64, activation='relu', name='dense_4'))
        model.add(Dropout(0.3, name='dropout_3'))
        
        # Final Layer (Dynamically Sized to match number of signs)
        model.add(Dense(num_actions, activation='softmax', name='output_layer')) 
    return model

# --- Placeholder definitions for load_model logic (simplified) ---
# These functions are called when training other models like 'transformer'
def lstm_v1(device_name, num_actions=0):
    return lstm_v3(device_name, num_actions) 
def lstm_v2(device_name, num_actions=0):
    return lstm_v3(device_name, num_actions)
def transformer(output_size=0, **kwargs):
    from tensorflow.keras.layers import GlobalAveragePooling1D 
    inputs = keras.Input(shape=(30, 150))
    x = GlobalAveragePooling1D()(inputs)
    outputs = layers.Dense(output_size, activation="softmax")(x)
    return keras.Model(inputs, outputs, name='transformer_model')


# --- COMPILATION FUNCTION (WITH FIXED LEARNING RATE) ---
def compile_model(model):
    adam = tf.keras.optimizers.Adam(1e-4) # Low learning rate for stability
    model.compile(optimizer=adam, loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    return model


# --- PRIMARY LOADING FUNCTION (USED by main.py and train.py) ---
def load_model(name='lstm_v3', pretrained=False, training=True, device='/cpu:0'):
    num_actions = get_num_actions()

    if not pretrained:
        # --- TRAINING/BUILD MODE (Called by train.py) ---
        if name == 'lstm_v1': model_builder = lstm_v1
        elif name == 'lstm_v2': model_builder = lstm_v2
        elif name == 'lstm_v3': model_builder = lstm_v3
        elif name == 'transformer': model_builder = transformer
        else: raise ValueError(f"Unknown model name: {name}")

        # Build the fresh model with dynamic size and device args
        if name.startswith('lstm'):
            model = model_builder(device, num_actions)
        elif name == 'transformer':
            model = model_builder(output_size=num_actions)
        
        # Final step for training mode: compile and return
        if training:
            model = compile_model(model)
        return model

    # --- INFERENCE/PRETRAINED MODE (Called by main.py) ---
    print(f"Loading Model from : isl_model.h5")
    
    try:
        # Load the saved model file, using the PatchedLSTM for compatibility
        model = tf.keras.models.load_model(
            'isl_model.h5',
            # We add PatchedLSTM here to handle the legacy 'time_major' argument
            custom_objects={'PatchedLSTM': PatchedLSTM, 'LSTM': PatchedLSTM} 
        )
        print("Model loaded successfully for inference.")
        return model
    except Exception as e:
        print(f"FATAL ERROR LOADING MODEL: {e}")
        print("Model loading failed. Ensure 'isl_model.h5' exists and was saved by a compatible Keras version.")
        raise