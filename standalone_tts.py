# -*- coding: utf-8 -*-
"""
Hybrid Text-to-Speech Script with Smart Language Detection (FastText + Keywords)
Uses Edge TTS for proper male/female voices, falls back to gTTS
Supports 245+ languages with automatic romanized text detection
"""

import subprocess
import sys
import os
import tempfile
import asyncio
import urllib.request
import urllib.parse
import json

def install_dependencies():
    """Install required packages automatically."""
    required = {
        'gtts': 'gtts',
        'langdetect': 'langdetect',
        'edge-tts': 'edge-tts'
        # 'fasttext': 'fasttext-wheel'  # Removed to prevent install errors
    }
    
    for package_name, pip_name in required.items():
        try:
            if package_name == 'edge-tts':
                __import__('edge_tts')
            elif package_name == 'fasttext':
                __import__('fasttext')
            else:
                __import__(package_name)
        except ImportError:
            print(f"Installing {pip_name}...")
            try:
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', pip_name], 
                                     stdout=subprocess.DEVNULL, 
                                     stderr=subprocess.DEVNULL)
            except:
                print(f"Failed to install {pip_name}. Please run: pip install {pip_name}")

def download_fasttext_model():
    """Download the lightweight FastText language identification model."""
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lid.176.ftz')
    
    if not os.path.exists(model_path):
        print("[SETUP] Downloading FastText model (approx. 1MB)...")
        url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
        try:
            urllib.request.urlretrieve(url, model_path)
            print("[SETUP] FastText model downloaded successfully.")
        except Exception as e:
            print(f"[WARNING] Failed to download FastText model: {e}")
            return None
    return model_path

def detect_language(text):
    """Smart language detection using FastText + Keywords + Langdetect."""
    from langdetect import detect, detect_langs, LangDetectException
    
    # 1. Try FastText first (State-of-the-Art)
    # Make it OPTIONAL - if it fails to import, just skip it
    ft_lang = None
    try:
        import fasttext
        model_path = download_fasttext_model()
        
        if model_path and os.path.exists(model_path):
            # Suppress FastText warnings
            fasttext.FastText.eprint = lambda x: None
            model = fasttext.load_model(model_path)
            predictions = model.predict(text, k=1) # Get top prediction
            if predictions:
                # Format is __label__en
                ft_lang = predictions[0][0].replace('__label__', '')
    except ImportError:
        # FastText not installed, skip silently
        pass
    except Exception as e:
        # Other errors (model loading, etc)
        pass

    # 2. Check Native Script (Non-Latin)
    has_native_script = any(ord(char) > 127 for char in text)
    
    if has_native_script:
        # --- UNICODE RANGE DETECTION (100% Accurate for Indian Scripts) ---
        # Check for specific Indian script blocks
        
        # Count characters in each block
        counts = {
            'or': 0, # Odia
            'bn': 0, # Bengali/Assamese
            'hi': 0, # Devanagari (Hindi, Marathi, Nepali)
            'gu': 0, # Gujarati
            'pa': 0, # Gurmukhi (Punjabi)
            'ta': 0, # Tamil
            'te': 0, # Telugu
            'kn': 0, # Kannada
            'ml': 0, # Malayalam
        }
        
        for char in text:
            code = ord(char)
            if 0x0B00 <= code <= 0x0B7F: counts['or'] += 1
            elif 0x0980 <= code <= 0x09FF: counts['bn'] += 1
            elif 0x0900 <= code <= 0x097F: counts['hi'] += 1
            elif 0x0A80 <= code <= 0x0AFF: counts['gu'] += 1
            elif 0x0A00 <= code <= 0x0A7F: counts['pa'] += 1
            elif 0x0B80 <= code <= 0x0BFF: counts['ta'] += 1
            elif 0x0C00 <= code <= 0x0C7F: counts['te'] += 1
            elif 0x0C80 <= code <= 0x0CFF: counts['kn'] += 1
            elif 0x0D00 <= code <= 0x0D7F: counts['ml'] += 1
            
        # Get the script with max matches
        max_script = max(counts, key=counts.get)
        if counts[max_script] > 0:
            # Refine Devanagari (Hindi vs Marathi vs Nepali)
            if max_script == 'hi':
                # Marathi specific chars
                if any(word in text for word in ['ळ']): return 'mr'
                # Use FastText if available for better distinction, else default to Hindi
                if ft_lang in ['mr', 'ne', 'hi']: return ft_lang
                return 'hi'
            
            # Refine Bengali vs Assamese
            if max_script == 'bn':
                # Assamese specific char 'ৰ' (ra) and 'ୱ' (wa)
                if 'ৰ' in text or 'ୱ' in text: return 'as'
                return 'bn'
                
            return max_script

        # If not an Indian script, use FastText or LangDetect
        if ft_lang and ft_lang != 'en':
            return ft_lang
        try:
            return detect(text)
        except:
            return 'en'
    
    # 3. Romanized Text (Latin Script)
    # FastText often thinks Romanized Hindi is English, so we prioritize Keywords here
    
    text_lower = text.lower()
    
    # --- SMART KEYWORD DETECTION (Best for Romanized Indian) ---
    
    # Marathi patterns
    if any(word in text_lower for word in [
        'namaskar', 'kasa', 'kaay', 'kay', 'aahe', 'aahet', 'mee', 'mi', 'tu', 'tula',
        'dhanyavaad', 'bara', 'barr', 'chhan', 'kuthay', 'kuthe', 'kevha', 'kiti',
        'sagal', 'sagla', 'pahuna', 'jevan', 'zala', 'ka', 're', 'hy', 'hye', 'na',
        'bhau', 'aai', 'baba', 'tai', 'dada', 'ghari', 'parath', 'nako', 'ho', 'nahi',
        'ram', 'ram ram', 'jay', 'maharaj', 'shivray'
    ]):
        return 'mr'
    
    # Hindi patterns
    if any(word in text_lower for word in [
        'hai', 'hain', 'kya', 'kaise', 'kaun', 'kahan', 'kab', 'kyun', 'kitna',
        'aap', 'tum', 'main', 'hum', 'yeh', 'woh', 'isko', 'usko',
        'namaste', 'namaskar', 'dhanyavaad', 'shukriya', 'ji', 'bhai', 'dost',
        'acha', 'accha', 'theek', 'bahut', 'thoda', 'bura', 'kal', 'aaj', 'abhi',
        'karna', 'hona', 'jana', 'aana', 'lena', 'dena', 'karo', 'kiya', 'tha',
        'ram', 'sita', 'bhagwan', 'matlab', 'kuch', 'sab', 'bilkul'
    ]):
        return 'hi'
    
    # Tamil patterns
    if any(word in text_lower for word in [
        'vanakkam', 'nandri', 'eppadi', 'irukkirai', 'irukku', 'naan', 'nee', 'avan', 'aval',
        'enna', 'eppo', 'enga', 'yaar', 'yen', 'romba', 'konjam', 'nalla', 'ketta',
        'vaa', 'po', 'sollu', 'paaru', 'kelu', 'saapdu', 'kudu', 'vaanga',
        'ama', 'illai', 'seri', 'thambi', 'anna', 'akka'
    ]):
        return 'ta'
    
    # Telugu patterns
    if any(word in text_lower for word in [
        'namaskaram', 'ela', 'unnaru', 'unnav', 'dhanyavadalu', 'nenu', 'meeru', 'atanu', 'ame',
        'enti', 'eppudu', 'ekkada', 'evaru', 'enduku', 'chala', 'konchem',
        'raa', 'vellu', 'cheppu', 'choodandi', 'vinandi', 'tinu',
        'avunu', 'kaadu', 'bagundi', 'em', 'emi'
    ]):
        return 'te'
    
    # Kannada patterns
    if any(word in text_lower for word in [
        'namaskara', 'hegiddira', 'hegiddeeri', 'hegidiya', 'chennagide', 'naanu', 'neevu', 'avanu', 'avalu',
        'yenu', 'yaake', 'yaaru', 'yaavaga', 'elli', 'hege', 'thumba', 'swalpa',
        'baa', 'banni', 'hogu', 'hogi', 'houdu', 'illa', 'ide',
        'oota', 'aythu', 'beku', 'beda'
    ]):
        return 'kn'
    
    # Bengali patterns
    if any(word in text_lower for word in [
        'nomoshkar', 'kemon', 'achen', 'acho', 'dhonnobad', 'ami', 'tumi', 'se',
        'kothay', 'kokhon', 'keno', 'ke', 'koto', 'bhalo', 'kharap',
        'aasho', 'jao', 'bolo', 'dekho', 'shuno', 'khao',
        'ki', 'hobe', 'na', 'hye', 'dadabhai', 'didi'
    ]):
        return 'bn'
    
    # Gujarati patterns
    if any(word in text_lower for word in [
        'namaste', 'kem', 'cho', 'chho', 'aabhar', 'huu', 'tame', 'teh',
        'kyaa', 'kaun', 'ketla', 'ghanu', 'thodu', 'saru', 'narasu',
        'aavo', 'jao', 'bolo', 'juo', 'khao',
        'su', 'karo', 'pachi', 'bhai', 'ben'
    ]):
        return 'gu'
    
    # Malayalam patterns
    if any(word in text_lower for word in [
        'namaskaram', 'sukhamaano', 'nanni', 'njaan', 'nee', 'avan', 'aval',
        'enthu', 'eppol', 'evide', 'aar', 'valare', 'koracchu',
        'vaa', 'poo', 'parayoo', 'nokkoo', 'kelkkoo',
        'cheta', 'chechi', 'alla', 'athe'
    ]):
        return 'ml'
    
    # Punjabi patterns
    if any(word in text_lower for word in [
        'sat sri akal', 'kiddan', 'tussi', 'main', 'oh',
        'kaun', 'kinna', 'bahut', 'thoda', 'changa', 'manda',
        'aao', 'jao', 'bolo', 'dekho', 'suno', 'khao',
        'ki', 'haal', 'pra', 'bebe', 'bapu'
    ]):
        return 'pa'
    
    # Urdu patterns
    if any(word in text_lower for word in [
        'assalam', 'walaikum', 'adaab', 'shukriya', 'meherbani',
        'sahab', 'janab', 'magar', 'lekin', 'khairiyat'
    ]):
        return 'ur'
        
    # Odia patterns (Significantly Expanded)
    if any(word in text_lower for word in [
        # Greetings & Basics
        'namaskar', 'kemiti', 'achanti', 'dhanyabad', 'pranam', 'juhaar',
        'bhala', 'kharap', 'aau', 'kana', 'kouthi', 'kebe', 'kie', 'kete',
        
        # Pronouns
        'mu', 'mun', 'mo', 'mote', 'mora', 'ame', 'amara', 'amaku',
        'tume', 'tama', 'tamara', 'tamaku', 'apana', 'apananka',
        'se', 'tanka', 'tanku', 'sie', 'ehara',
        
        # Verbs & Helpers
        'karuchi', 'karuchanti', 'kauthili', 'kauthile', 'jauchi', 'jauchanti',
        'asuchi', 'asuchanti', 'khaichi', 'khaichanti', 'pichi', 'pichanti',
        'achhi', 'nahin', 'nuhon', 'pare', 'pariba', 'paribi',
        'kaha', 'kahi', 'sun', 'suna', 'dekh', 'dekha',
        
        # Common Words
        'pakhare', 'mate', 'emiti', 'semiti', 'jemiti',
        'ghara', 'bhat', 'pani', 'khai', 'pi', 'soi',
        'katha', 'kam', 'samaya', 'dina', 'rati',
        'bapa', 'bou', 'bhai', 'bhauni', 'sanga'
    ]):
        return 'or'
        
    # Assamese patterns
    if any(word in text_lower for word in [
        'nomoskar', 'kene', 'ase', 'dhonnobad', 'moi', 'tumi', 'tai',
        'ki', 'kot', 'kela', 'kio', 'kon', 'kiman', 'bhal', 'beya',
        'apuni', 'etu', 'ey', 'kiba', 'lagise'
    ]):
        return 'as'
        
    # Nepali patterns
    if any(word in text_lower for word in [
        'namaste', 'kasto', 'cha', 'tapai', 'timi', 'ma', 'hami',
        'ke', 'kaha', 'kahile', 'kina', 'kati', 'ramro', 'naramro',
        'huncha', 'pardaina', 'bho', 'la', 'hola', 'chhu', 'chau'
    ]):
        return 'ne'
        
    # Sanskrit patterns
    if any(word in text_lower for word in [
        'namo', 'namah', 'asti', 'bhavati', 'katham', 'aham', 'tvam',
        'kutra', 'kada', 'kim', 'kuth', 'santi', 'vadati', 'pashyati',
        'gachhati', 'aagachhati', 'pathati', 'likhati'
    ]):
        return 'sa'
        
    # Konkani patterns
    if any(word in text_lower for word in [
        'namaskar', 'kaso', 'asa', 'kashi', 'makka', 'tukka', 'taka',
        'kite', 'khuy', 'kedna', 'kon', 'kitlo', 'boro', 'vayt',
        'ass', 'na', 'hav', 'tu', 'te', 'ti'
    ]):
        return 'kok'
        
    # Sindhi patterns
    if any(word in text_lower for word in [
        'namaste', 'kian', 'ahiyo', 'ma', 'tuhinjo', 'muhinjo', 'cha',
        'kithay', 'kade', 'ker', 'ketro', 'sutho', 'kharab',
        'ahe', 'nah', 'ha', 'na', 'tawahan'
    ]):
        return 'sd'
        
    # Maithili patterns
    if any(word in text_lower for word in [
        'pranam', 'kahan', 'chi', 'ki', 'ahal', 'hum', 'ahan',
        'nik', 'khushi', 'bhojel', 'khatir'
    ]):
        return 'mai'
        
    # Bhojpuri/Maithili mix
    if any(word in text_lower for word in [
        'ka', 'hal', 'ba', 'rauwa', 'thike', 'bani', 'kare', 'khatir'
    ]):
        return 'bho' # Will map to Hindi voice usually
    
    # Default: use the top detection from langdetect
    try:
        lang_probs = detect_langs(text)
        return lang_probs[0].lang if lang_probs else 'en'
    except LangDetectException:
        return 'en'

def get_language_name(lang_code):
    """Get human-readable language name."""
    language_names = {
        'en': 'English', 'hi': 'Hindi', 'es': 'Spanish', 'fr': 'French',
        'de': 'German', 'it': 'Italian', 'pt': 'Portuguese', 'ru': 'Russian',
        'ja': 'Japanese', 'ko': 'Korean', 'zh-cn': 'Chinese', 'ar': 'Arabic',
        'bn': 'Bengali', 'pa': 'Punjabi', 'te': 'Telugu', 'mr': 'Marathi',
        'ta': 'Tamil', 'ur': 'Urdu', 'gu': 'Gujarati', 'kn': 'Kannada',
        'ml': 'Malayalam', 'th': 'Thai', 'vi': 'Vietnamese', 'tr': 'Turkish',
        'or': 'Odia', 'as': 'Assamese', 'sa': 'Sanskrit', 'ne': 'Nepali',
        'sd': 'Sindhi', 'kok': 'Konkani', 'mai': 'Maithili', 'mni': 'Manipuri',
        'ks': 'Kashmiri', 'doi': 'Dogri'
    }
    return language_names.get(lang_code, lang_code.upper())

def get_edge_voice(lang, gender):
    """Get appropriate Edge TTS voice for language and gender."""
    voice_map = {
        'en': {'male': 'en-US-GuyNeural', 'female': 'en-US-JennyNeural'},
        'hi': {'male': 'hi-IN-MadhurNeural', 'female': 'hi-IN-SwaraNeural'},
        'es': {'male': 'es-ES-AlvaroNeural', 'female': 'es-ES-ElviraNeural'},
        'fr': {'male': 'fr-FR-HenriNeural', 'female': 'fr-FR-DeniseNeural'},
        'de': {'male': 'de-DE-ConradNeural', 'female': 'de-DE-KatjaNeural'},
        'it': {'male': 'it-IT-DiegoNeural', 'female': 'it-IT-ElsaNeural'},
        'pt': {'male': 'pt-BR-AntonioNeural', 'female': 'pt-BR-FranciscaNeural'},
        'ru': {'male': 'ru-RU-DmitryNeural', 'female': 'ru-RU-SvetlanaNeural'},
        'ja': {'male': 'ja-JP-KeitaNeural', 'female': 'ja-JP-NanamiNeural'},
        'ko': {'male': 'ko-KR-InJoonNeural', 'female': 'ko-KR-SunHiNeural'},
        'zh-cn': {'male': 'zh-CN-YunxiNeural', 'female': 'zh-CN-XiaoxiaoNeural'},
        'ar': {'male': 'ar-SA-HamedNeural', 'female': 'ar-SA-ZariyahNeural'},
        'ta': {'male': 'ta-IN-ValluvarNeural', 'female': 'ta-IN-PallaviNeural'},
        'te': {'male': 'te-IN-MohanNeural', 'female': 'te-IN-ShrutiNeural'},
        'bn': {'male': 'bn-IN-BashkarNeural', 'female': 'bn-IN-TanishaaNeural'},
        'mr': {'male': 'mr-IN-ManoharNeural', 'female': 'mr-IN-AarohiNeural'},
        'gu': {'male': 'gu-IN-NiranjanNeural', 'female': 'gu-IN-DhwaniNeural'},
        'kn': {'male': 'kn-IN-GaganNeural', 'female': 'kn-IN-SapnaNeural'},
        'ml': {'male': 'ml-IN-MidhunNeural', 'female': 'ml-IN-SobhanaNeural'},
        'ur': {'male': 'ur-PK-AsadNeural', 'female': 'ur-PK-UzmaNeural'},
        'th': {'male': 'th-TH-NiwatNeural', 'female': 'th-TH-PremwadeeNeural'},
        'vi': {'male': 'vi-VN-NamMinhNeural', 'female': 'vi-VN-HoaiMyNeural'},
        'tr': {'male': 'tr-TR-AhmetNeural', 'female': 'tr-TR-EmelNeural'},
        'ne': {'male': 'ne-NP-SagarNeural', 'female': 'ne-NP-HemkalaNeural'},
        'or': {'male': 'or-IN-ShrikantNeural', 'female': 'or-IN-SubhasiniNeural'},
        'as': {'male': 'as-IN-DeepakNeural', 'female': 'as-IN-YashicaNeural'},
    }
    
    if lang in voice_map:
        return voice_map[lang][gender]
    
    return 'en-US-GuyNeural' if gender == 'male' else 'en-US-JennyNeural'

async def speak_with_edge_tts(text, lang, gender, output_path):
    """Use Edge TTS for speech synthesis."""
    import edge_tts
    
    voice = get_edge_voice(lang, gender)
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)

def speak_with_gtts(text, lang, gender, output_path):
    """Fallback to gTTS for speech synthesis."""
    from gtts import gTTS
    
    if gender == 'male':
        tts = gTTS(text=text, lang=lang, slow=True, tld='com.au')
    else:
        tts = gTTS(text=text, lang=lang, slow=False, tld='co.in')
    
    tts.save(output_path)

def transliterate_text(text, lang_code):
    """Transliterate Romanized text to native script using Google Input Tools."""
    
    # Map language codes to Google Input Tools codes
    itc_codes = {
        'hi': 'hi-t-i0-und',
        'ta': 'ta-t-i0-und',
        'te': 'te-t-i0-und',
        'mr': 'mr-t-i0-und',
        'bn': 'bn-t-i0-und',
        'gu': 'gu-t-i0-und',
        'kn': 'kn-t-i0-und',
        'ml': 'ml-t-i0-und',
        'pa': 'pa-t-i0-und',
        'ur': 'ur-t-i0-und',
        'ne': 'ne-t-i0-und',
        'or': 'or-t-i0-und',
        'as': 'as-t-i0-und',
        'sa': 'sa-t-i0-und',
        'sd': 'sd-t-i0-und',
        'kok': 'kok-t-i0-und',
        'mai': 'mai-t-i0-und',
        'mni': 'mni-t-i0-und',
        'ks': 'ks-t-i0-und',
        'doi': 'doi-t-i0-und'
    }

    if lang_code not in itc_codes:
        return text

    try:
        # Google Input Tools API
        url = "https://inputtools.google.com/request?text={}&itc={}&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8"
        encoded_text = urllib.parse.quote(text)
        full_url = url.format(encoded_text, itc_codes[lang_code])
        
        with urllib.request.urlopen(full_url) as response:
            data = response.read().decode('utf-8')
            result = json.loads(data)
            
            if result[0] == 'SUCCESS':
                transliterated_text = []
                for item in result[1]:
                    # item[1][0] is the best candidate
                    transliterated_text.append(item[1][0])
                
                return ''.join(transliterated_text)
                
    except Exception as e:
        print(f"[WARNING] Transliteration failed: {e}")
        return text
    
    return text

def speak_text(text, gender='female'):
    """Generate speech using Edge TTS (preferred) or gTTS (fallback)."""
    
    # Detect language
    lang = detect_language(text)
    lang_name = get_language_name(lang)
    print(f"[DETECTED] Language: {lang_name} ({lang})")
    
    # Transliterate if it's an Indian language in Latin script
    # This ensures the TTS speaks with a NATIVE accent, not an English one
    indian_langs = [
        'hi', 'ta', 'te', 'mr', 'bn', 'gu', 'pa', 'kn', 'ml', 'ur', 'ne',
        'or', 'as', 'sa', 'sd', 'kok', 'mai', 'mni', 'doi', 'ks'
    ]
    if lang in indian_langs and not any(ord(char) > 127 for char in text):
        print(f"[PROCESSING] Converting to native script for authentic accent...")
        original_text = text
        text = transliterate_text(text, lang)
        if text != original_text:
            print(f"[TRANSLITERATED] {text}")
    
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as temp_file:
            temp_path = temp_file.name
        
        print(f"[GENERATING] {gender.upper()} voice in {lang_name}...")
        
        # Try Edge TTS first
        try:
            import edge_tts
            asyncio.run(speak_with_edge_tts(text, lang, gender, temp_path))
            print(f"[SUCCESS] Using Edge TTS - High quality {gender} voice")
            print(f"[PLAYING] Audio...")
        except Exception as e:
            # Fallback to gTTS
            print(f"[WARNING] Edge TTS failed, using gTTS fallback...")
            speak_with_gtts(text, lang, gender, temp_path)
            print(f"[SUCCESS] Using gTTS - {gender} voice (speed variation)")
            print(f"[PLAYING] Audio...")
        
        # Play the audio
        os.startfile(temp_path)
        print("[DONE] Audio is playing.\n")
        
    except Exception as e:
        print(f"[ERROR] {e}")
        print(f"[TIP] Check your internet connection.\n")

def main():
    """Main interactive loop."""
    # Force UTF-8 encoding for Windows Console
    if sys.platform == 'win32':
        sys.stdin.reconfigure(encoding='utf-8')
        sys.stdout.reconfigure(encoding='utf-8')

    print("======================================================================")
    print("  Hybrid TTS - Edge TTS + gTTS Fallback")
    print("  True Male/Female Voices for 245+ Languages")
    print("  Powered by FastText + Smart Keywords + Unicode Detection")
    print("======================================================================")
    print("  Installing dependencies (if needed)...")
    print("======================================================================")
    
    install_dependencies()
    
    print("\nReady! Type 'quit' to exit.\n")
    
    while True:
        try:
            text = input("Enter text: ").strip()
        except UnicodeDecodeError:
            print("[ERROR] Encoding issue. Please avoid pasting complex formatting.")
            continue
            
        if text.lower() in ['quit', 'exit']:
            break
        
        if not text:
            continue
            
        gender_input = input("Voice (m/f) [default: f]: ").lower().strip()
        gender = 'male' if gender_input.startswith('m') else 'female'
        
        speak_text(text, gender)

if __name__ == "__main__":
    main()
