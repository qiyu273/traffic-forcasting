#!/usr/bin/python3
import time
import subprocess
import sys

def main():
    delay_minutes = 30
    delay_seconds = delay_minutes * 60
    
    print(f"[Timer] Started, will begin PeMSD8 training in {delay_minutes} minutes...")
    print(f"[Time]  Current time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[Start] Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time() + delay_seconds))}")
    print("-" * 60)
    
    try:
        time.sleep(delay_seconds)
        
        print("\n" + "=" * 60)
        print(f"[Timer] Time's up! Starting PeMSD8 training...")
        print(f"[Time]  Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
        
        subprocess.run([sys.executable, 'main.py'], check=True)
        
    except KeyboardInterrupt:
        print("\n[Stop] Timer has been manually interrupted")
    except Exception as e:
        print(f"\n[Error] An error occurred: {e}")

if __name__ == "__main__":
    main()
