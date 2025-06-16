import os
from flask import Flask, request, send_file, jsonify, Response
import numpy as np
import tensorflow as tf
from music21 import note, chord, stream, midi, instrument
import warnings
import traceback 
import hashlib
warnings.filterwarnings("ignore", category=UserWarning, module='music21')

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'my_music_generation_model_2.keras')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'generated_music')

os.makedirs(OUTPUT_DIR, exist_ok=True)
model = None
pitchnames = [] 
int_to_note = {} 
SEQUENCE_LENGTH = 40 
GENERATION_LENGTH = 50 

def load_music_model():
    """Loads the pre-trained Keras model and necessary mappings."""
    global model, pitchnames, int_to_note
    print(f"--- APP STARTUP: Attempting to load model from: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"--- ERROR: Model file not found at {MODEL_PATH}. Please train and save your model to this location.")
        return False

    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("--- APP STARTUP: Model loaded successfully!")
        print(f"--- APP STARTUP: Loaded model's input shape: {model.input_shape}")
        output_shape = model.output_shape[-1]
        print(f"--- MODEL OUTPUT SHAPE: {output_shape}")

        pitchnames = [f"NOTE_{i}" for i in range(output_shape)]
        int_to_note = {i: f"NOTE_{i}" for i in range(output_shape)}

        if not pitchnames:
            print("--- WARNING: `pitchnames` is empty after loading. Music generation might fail.")
        if not int_to_note:
            print("--- WARNING: `int_to_note` is empty after loading. Music generation might fail.")

        print(f"--- APP STARTUP: Model vocabulary size: {len(pitchnames)}")
        return True
    except Exception as e:
        print(f"--- FATAL ERROR DURING MODEL LOAD: {e}")
        traceback.print_exc()
        return False
if not load_music_model():
    print("--- APP STARTUP: Failed to load music model during startup. Application will not function correctly.")

@app.route('/')
def index():
    """Serves the index.html file."""
    print("--- REQUEST: Serving index.html")
    try:
        with open(os.path.join(os.path.dirname(__file__), 'index.html'), 'r') as f:
            return Response(f.read(), mimetype='text/html')
    except FileNotFoundError:
        print("--- ERROR: index.html not found.")
        return "index.html not found. Please ensure it's in the same directory as app.py", 404

@app.route('/style.css')
def serve_css():
    """Serves the style.css file."""
    print("--- REQUEST: Serving style.css")
    try:
        with open(os.path.join(os.path.dirname(__file__), 'style.css'), 'r') as f:
            return Response(f.read(), mimetype='text/css')
    except FileNotFoundError:
        print("--- ERROR: style.css not found.")
        return "style.css not found. Please ensure it's in the same directory as app.py", 404

@app.route('/script.js')
def serve_js():
    """Serves the script.js file."""
    print("--- REQUEST: Serving script.js")
    try:
        with open(os.path.join(os.path.dirname(__file__), 'script.js'), 'r') as f:
            return Response(f.read(), mimetype='application/javascript')
    except FileNotFoundError:
        print("--- ERROR: script.js not found.")
        return "script.js not found. Please ensure it's in the same directory as app.py", 404

@app.route('/test-connection')
def test_connection():
    """A simple route to test if the Flask server is reachable."""
    print("--- REQUEST: /test-connection endpoint hit ---")
    return jsonify({'message': 'Connection successful!'}), 200


@app.route('/generate-music', methods=['POST'])
def generate_music():
    """
    API endpoint to generate music using the loaded RNN model.
    Expects a JSON payload with a 'seed_text' field.
    """
    print("--- REQUEST: /generate-music endpoint hit ---")
    print(f"--- DEBUG: Request method: {request.method} ---") 
    if model is None:
        print("--- ERROR: Model is None at start of generate_music. ---")
        return jsonify({'error': 'Music generation model not loaded or failed to load.'}), 500
    data = request.get_json()
    seed_text = data.get('seed_text', '').strip()
    print(f"--- DEBUG: Received seed_text: '{seed_text}'")
    try:
        print("--- DEBUG: Starting music generation process ---")
        note_to_int = {note_val: i for i, note_val in enumerate(pitchnames)}
        if not pitchnames:
            print("--- ERROR: pitchnames is empty in generate_music!")
            return jsonify({'error': 'Model vocabulary (pitchnames) is empty. Cannot generate music.'}), 500
        pattern = []
        if seed_text:
            if seed_text in note_to_int:
                pattern = [note_to_int[seed_text]]
                print(f"--- DEBUG: Seed '{seed_text}' found, encoded to {pattern[0]}")
            else:
                print(f"--- DEBUG: Warning: Provided seed '{seed_text}' not found in vocabulary. Using random start.")
                pattern = [note_to_int[np.random.choice(pitchnames)]]
                print(f"--- DEBUG: Using random seed: {int_to_note[pattern[0]]}")
        else:
            pattern = [note_to_int[np.random.choice(pitchnames)]]
            print(f"--- DEBUG: No seed provided, using random seed: {int_to_note[pattern[0]]}")

        if len(pattern) < SEQUENCE_LENGTH:
            if pattern:
                pattern = pattern * (SEQUENCE_LENGTH // len(pattern)) + pattern[:(SEQUENCE_LENGTH % len(pattern))]
            else:
                pattern = [note_to_int[np.random.choice(pitchnames)]] * SEQUENCE_LENGTH
        pattern = pattern[-SEQUENCE_LENGTH:]
        print(f"--- DEBUG: Prepared pattern length: {len(pattern)}")
        print(f"--- DEBUG: First 5 elements of prepared pattern (encoded): {pattern[:5]}")
        prediction_output = []
        current_input = np.reshape(pattern, (1, SEQUENCE_LENGTH, 1)) / float(len(pitchnames))
        print(f"--- DEBUG: Initial current_input shape: {current_input.shape}")
        print("--- DEBUG: Starting model prediction loop ---")

        for note_index in range(GENERATION_LENGTH):
            try:
                prediction = model.predict(current_input, verbose=0)[0]
                index = np.argmax(prediction)
                if index < len(int_to_note):
                    result = int_to_note[index]
                    prediction_output.append(result)
                else:
                    print(f"--- WARNING: Predicted index {index} is out of bounds for int_to_note (size {len(int_to_note)}). Skipping this prediction.")
                    continue 
                next_input_note_encoded = np.array([[index / float(len(pitchnames))]])
                current_input = np.append(current_input[:, 1:, :], next_input_note_encoded.reshape(1, 1, 1), axis=1)
            except Exception as inner_e:
                print(f"--- ERROR: Exception during model prediction/input update at step {note_index}: {inner_e}")
                raise
        print(f"--- DEBUG: Model prediction loop complete. Output length: {len(prediction_output)}")
        print(f"--- DEBUG: First 5 elements of prediction_output: {prediction_output[:5]}")

        print("--- DEBUG: Starting MIDI stream conversion ---")
        offset = 0
        midi_stream = stream.Stream()
        for pattern_element in prediction_output:
            try:
                if '.' in pattern_element:
                    notes_in_chord_midi = [int(n) for n in pattern_element.split('.')]
                    notes_for_chord = []
                    for midi_val in notes_in_chord_midi:
                        new_note_obj = note.Note()
                        new_note_obj.pitch.midi = midi_val 
                        new_note_obj.storedInstrument = instrument.Piano()
                        notes_for_chord.append(new_note_obj)
                    new_chord = chord.Chord(notes_for_chord)
                    new_chord.offset = offset
                    midi_stream.append(new_chord)
                elif pattern_element.isdigit(): 
                    new_note = note.Note()
                    new_note.pitch.midi = int(pattern_element)
                    new_note.offset = offset
                    new_note.storedInstrument = instrument.Piano()
                    midi_stream.append(new_note)
                else: 
                    try:
                        new_note = note.Note(pattern_element)
                    except Exception as e_note_parse:
                        print(f"--- DEBUG: Failed to parse '{pattern_element}' as a music21 note name: {e_note_parse}")
                        print(f"--- DEBUG: Attempting to parse as synthetic note: {pattern_element}")
                        
                        midi_number = 60 
                        try:
                            if pattern_element.startswith("NOTE_"):
                                num_part = int(pattern_element.split("_")[-1])
                                midi_number = 21 + (num_part % 88) 
                                print(f"--- DEBUG: Mapped synthetic note {pattern_element} to MIDI {midi_number}")
                            else:
                                midi_number = int(pattern_element)
                                print(f"--- DEBUG: Treated unknown note '{pattern_element}' as MIDI number {midi_number}")
                        except ValueError as ve:
                            print(f"--- ERROR: Could not convert '{pattern_element}' to a MIDI number. Using default. {ve}")
                        except Exception as unhandled_e:
                            print(f"--- ERROR: Unhandled error in synthetic note parsing for '{pattern_element}': {unhandled_e}")

                    new_note = note.Note()
                    new_note.pitch.midi = midi_number
                    new_note.offset = offset
                    new_note.storedInstrument = instrument.Piano()
                    midi_stream.append(new_note)
            except Exception as e:
                print(f"--- ERROR: music21 parsing failed for element '{pattern_element}': {e}")
                pass
            offset += 0.5

        print("--- DEBUG: MIDI stream creation complete.")
        midi_file_path = os.path.join(OUTPUT_DIR, f"generated_music_{os.urandom(4).hex()}.mid")
        print(f"--- DEBUG: Attempting to write MIDI file to: {midi_file_path}")
        midi_stream.write('midi', fp=midi_file_path)
        print(f"--- DEBUG: MIDI file saved successfully.")
        print("--- DEBUG: Sending JSON response to frontend. ---")
        return jsonify({'midi_file': os.path.basename(midi_file_path)})

    except Exception as e:
        print(f"--- FATAL ERROR: An unexpected error occurred during music generation: {e}")
        traceback.print_exc()
        return jsonify({'error': f'A critical backend error occurred: {e}'}), 500

@app.route('/download-music/<filename>')
def download_music(filename):
    """
    Endpoint to serve the generated MIDI file for download/playback.
    """
    print(f"--- REQUEST: Serving /download-music/{filename} ---")
    try:
        return send_file(os.path.join(OUTPUT_DIR, filename), as_attachment=False, mimetype='audio/midi')
    except FileNotFoundError:
        print(f"--- ERROR: File {filename} not found for download.")
        return f"File {filename} not found.", 404
    except Exception as e:
        print(f"--- ERROR: Error serving file {filename}: {e}")
        traceback.print_exc()
        return "Internal server error during file download.", 500

if __name__ == '__main__':
    app.run(debug=True)