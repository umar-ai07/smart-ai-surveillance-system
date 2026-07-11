import threading
import time
import os
import winsound

# Alert cooldown in seconds — avoid spam
ALERT_COOLDOWN = 10
last_sound_time = {}

# Alert sound frequencies for different threats
THREAT_SOUNDS = {
    'weapon':  (1500, 800),   # High frequency, long beep
    'fire':    (1000, 500),   # Medium frequency, medium beep
    'unknown': (800,  400),   # Lower frequency, short beep
    'mask':    (600,  300),   # Lowest frequency, short beep
    'default': (1000, 500),   # Default beep
}

def play_beep(threat_type):
    """Play system beep based on threat type"""
    freq, duration = THREAT_SOUNDS.get(threat_type, THREAT_SOUNDS['default'])
    try:
        # Play 3 beeps for weapon/fire (high priority)
        if threat_type in ['weapon', 'fire']:
            for _ in range(3):
                winsound.Beep(freq, duration)
                time.sleep(0.1)
        else:
            winsound.Beep(freq, duration)
    except Exception as e:
        print(f"[ERROR] Sound failed: {e}")

def play_alert_sound(threat_type):
    """Play alert sound in separate thread — non blocking"""

    current_time = time.time()

    # Check cooldown
    if threat_type in last_sound_time:
        elapsed = current_time - last_sound_time[threat_type]
        if elapsed < ALERT_COOLDOWN:
            print(f"[COOLDOWN] Sound suppressed for {threat_type} ({elapsed:.1f}s ago)")
            return False

    def _play():
        play_beep(threat_type)
        print(f"[SOUND] Alert played for {threat_type}")

    last_sound_time[threat_type] = current_time
    thread = threading.Thread(target=_play, daemon=True)
    thread.start()
    return True

def test_all_sounds():
    """Test all alert sounds"""
    print("Testing all alert sounds...")
    for threat in ['weapon', 'fire', 'unknown', 'mask']:
        print(f"Playing sound for: {threat}")
        play_alert_sound(threat)
        time.sleep(3)
    print("Sound test complete!")

if __name__ == "__main__":
    test_all_sounds()