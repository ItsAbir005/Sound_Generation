# Sound Generation

Sound Generation is a Flask web application that generates original piano music using a trained LSTM (Keras/TensorFlow) sequence model. Given an optional starting note or chord as a seed, the model predicts a sequence of notes/chords, which are assembled into a MIDI file and returned to the browser for playback and download.

## Overview

The application loads a pre-trained Keras model (`my_music_generation_model_2.keras`) at startup. On each generation request, it:

1. Encodes the provided seed (a note name such as `C4`, a chord such as `6.10.1`, or a random seed if none is given) into the model's vocabulary.
2. Pads/repeats the seed to match the model's expected input sequence length.
3. Runs an autoregressive prediction loop, feeding each predicted note back into the model to generate a set number of notes.
4. Converts the resulting sequence into a `music21` stream of notes and chords.
5. Writes the stream to a MIDI file and returns its filename to the client.
6. Serves the MIDI file for in-browser playback and download.

## Features

- LSTM-based music generation using a pre-trained Keras/TensorFlow model.
- Accepts an optional seed note or chord to influence the generated sequence, or generates from a random seed.
- Converts model output into a valid MIDI file using `music21`.
- Simple single-page web interface for entering a seed, triggering generation, and playing back or downloading the result.
- Generated MIDI files are saved to a `generated_music/` directory with unique filenames.

## Tech Stack

| Layer          | Technology                              |
|----------------|------------------------------------------|
| Backend        | Python, Flask, Flask-Cors                |
| Model / ML     | TensorFlow, Keras                        |
| Music encoding | music21, mido, pretty_midi               |
| Numerics       | NumPy                                    |
| Frontend       | HTML, Tailwind CSS (CDN), vanilla JavaScript |
| Deployment     | Gunicorn                                 |

## Requirements

- Python 3.9+
- A trained Keras model file named `my_music_generation_model_2.keras`, placed in the project root (this file is not included in the repository and must be supplied separately)

Key dependencies (see `requirements.txt` for the full pinned list):
```
Flask==3.1.1
flask-cors==6.0.0
tensorflow
keras==3.10.0
music21==9.7.0
mido==1.3.3
pretty_midi==0.2.10
numpy==1.26.4
gunicorn
```

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/ItsAbir005/Sound_Generation.git
cd Sound_Generation
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add the trained model
Place your trained model file at the project root as:
```
my_music_generation_model_2.keras
```
The application will fail to start correctly (music generation will be unavailable) if this file is missing.

### 4. Run the application
```bash
python app.py
```
The server starts in debug mode on `http://127.0.0.1:5000`.

For production, use Gunicorn instead:
```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

## Usage

1. Open the application in a browser.
2. Optionally enter a starting seed (a note name such as `C4`, or a chord expressed as MIDI numbers such as `6.10.1`). Leave it blank for a random seed.
3. Click **Generate Music**.
4. Once generation completes, play the result using the built-in audio player or download the MIDI file.

Note: MIDI playback support varies by browser; some browsers may not render MIDI audio natively.

## API

### `GET /`
Serves the main web interface (`index.html`).

### `GET /style.css`, `GET /script.js`
Serve the frontend stylesheet and script.

### `GET /test-connection`
Health/connectivity check. Returns:
```json
{"message": "Connection successful!"}
```

### `POST /generate-music`
Generates a new music sequence.

Request body (JSON):

| Field       | Type   | Description                                                                 |
|-------------|--------|-------------------------------------------------------------------------------|
| `seed_text` | string | Optional. A note name (e.g. `C4`) or chord (e.g. `6.10.1`) to seed generation. If omitted or not recognized, a random seed is used. |

Response (JSON):
```json
{"midi_file": "generated_music_<random_hex>.mid"}
```

On failure, returns a JSON error object with an appropriate HTTP status code.

### `GET /download-music/<filename>`
Serves a previously generated MIDI file for playback or download.

## Project Structure

```
Sound_Generation/
├── app.py                          # Flask backend: model loading, generation, MIDI conversion, routes
├── index.html                      # Web interface
├── script.js                       # Frontend logic (request handling, playback, download)
├── style.css                       # Styling
├── generated_music/                # Output directory for generated MIDI files
├── requirements.txt                # Python dependencies
└── my_music_generation_model_2.keras   # Trained model (not included;)
```
## Notes and Limitations

- The model's vocabulary is inferred from its output layer shape at load time (`NOTE_0`, `NOTE_1`, ...), rather than from a saved mapping file; this means seed text must match this generic naming unless the loading logic is adapted to a specific vocabulary mapping.
- Generated output length is fixed by `GENERATION_LENGTH` (default 50 notes) and input context by `SEQUENCE_LENGTH` (default 40), both configurable in `app.py`.
- All generated notes currently use a Piano instrument voicing.
- Generated MIDI files accumulate in `generated_music/` and are not automatically cleaned up.
## Contributing

Contributions, issues, and feature requests are welcome. Please open an issue or submit a pull request.

## License

No license file is currently included in this repository. Consider adding one (for example, MIT) before accepting external contributions.
