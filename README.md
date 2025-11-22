# Hybrid Text-to-Speech (TTS) with Smart Language Detection

This project is a robust Text-to-Speech application that leverages **Edge TTS** for high-quality, natural-sounding voices and falls back to **gTTS** (Google Text-to-Speech) when necessary. It features an advanced language detection system optimized for Indian languages, capable of handling both native scripts and Romanized text.

## Features

-   **High-Quality Voices**: Uses Microsoft Edge's online TTS service for realistic male and female voices.
-   **Smart Language Detection**:
    -   **FastText**: Uses Facebook's FastText model for state-of-the-art language identification.
    -   **Unicode Range Detection**: 100% accurate detection for Indian scripts (Hindi, Bengali, Odia, Tamil, Telugu, etc.).
    -   **Keyword Detection**: Heuristic-based detection for Romanized Indian languages (e.g., "Namaskar", "Kaisa hai").
-   **Automatic Transliteration**: Converts Romanized Indian text (e.g., "Mera naam Rahul hai") into its native script (e.g., "मेरा नाम राहुल है") before generating speech. This ensures the TTS engine uses the correct native accent instead of an anglicized one.
-   **Broad Language Support**: Supports over 245 languages.
-   **Fallback Mechanism**: Automatically switches to gTTS if Edge TTS fails.
-   **Cross-Platform**: Works on Windows, macOS, and Linux.

## Prerequisites

-   Python 3.6 or higher
-   Internet connection (required for TTS services)

## Installation

1.  Clone the repository:
    ```bash
    git clone <your-repo-url>
    cd <repo-name>
    ```

2.  The script automatically installs required dependencies (`edge-tts`, `gtts`, `langdetect`) on the first run. However, you can manually install them if you prefer:
    ```bash
    pip install edge-tts gtts langdetect
    ```

    *Note: The script also attempts to download a lightweight FastText model (`lid.176.ftz`) for enhanced detection.*

## Usage

Run the script directly from the command line:

```bash
python standalone_tts.py
```

### Interactive Mode

1.  **Enter Text**: Type or paste the text you want to convert to speech.
2.  **Select Voice**: Choose between Male (`m`) or Female (`f`) voice (default is Female).
3.  **Listen**: The audio will be generated and played automatically.

### Example

```text
Enter text: Namaskar, kaise hain aap?
Voice (m/f) [default: f]: m
[DETECTED] Language: Hindi (hi)
[PROCESSING] Converting to native script for authentic accent...
[TRANSLITERATED] नमस्कार, कैसे हैं आप?
[GENERATING] MALE voice in Hindi...
[SUCCESS] Using Edge TTS - High quality male voice
[PLAYING] Audio...
```

## Supported Languages (Highlights)

-   **Indian**: Hindi, Bengali, Marathi, Telugu, Tamil, Gujarati, Kannada, Malayalam, Punjabi, Odia, Assamese, Urdu, Sanskrit, Nepali, Sindhi, Konkani, Maithili, Dogri, Kashmiri, Manipuri.
-   **Global**: English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Korean, Chinese, Arabic, Thai, Vietnamese, Turkish, and many more.

## License

This project is open-source and available under the MIT License.
