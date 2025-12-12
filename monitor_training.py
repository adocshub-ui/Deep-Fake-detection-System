"""
Live Training Monitor
Provides real-time status updates for model training
"""

import os
import time
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timedelta
import psutil
import json

def get_python_processes():
    """Get all Python processes"""
    processes = []
    for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_info', 'create_time', 'cmdline']):
        try:
            if proc.info['name'] and 'python' in proc.info['name'].lower():
                processes.append(proc.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return processes

def find_training_process():
    """Find the training process"""
    procs = get_python_processes()
    training_procs = []
    
    for proc in procs:
        cmdline = proc.get('cmdline', [])
        if cmdline:
            cmdline_str = ' '.join(cmdline)
            if 'train' in cmdline_str.lower() and ('train_all_models' in cmdline_str or 'train_image' in cmdline_str or 'train_video' in cmdline_str or 'train_face' in cmdline_str):
                training_procs.append(proc)
    
    return training_procs

def get_model_files():
    """Get all model files and their timestamps"""
    model_dir = Path('models')
    if not model_dir.exists():
        return []
    
    models = []
    for model_file in model_dir.glob('*.pt'):
        stat = model_file.stat()
        models.append({
            'name': model_file.name,
            'size_mb': round(stat.st_size / (1024 * 1024), 2),
            'modified': datetime.fromtimestamp(stat.st_mtime),
            'age_seconds': time.time() - stat.st_mtime
        })
    
    return sorted(models, key=lambda x: x['modified'], reverse=True)

def format_time(seconds):
    """Format seconds into readable time"""
    if seconds < 60:
        return f"{int(seconds)}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"

def format_size(size_mb):
    """Format size in MB"""
    if size_mb < 1024:
        return f"{size_mb:.2f} MB"
    else:
        return f"{size_mb / 1024:.2f} GB"

def estimate_progress(models):
    """Estimate training progress based on model files"""
    if not models:
        return "Starting..."
    
    # Check for image model
    image_model = next((m for m in models if 'image' in m['name'].lower()), None)
    video_model = next((m for m in models if 'video' in m['name'].lower() and 'face' in m['name'].lower()), None)
    
    status = []
    
    if image_model:
        age_minutes = image_model['age_seconds'] / 60
        if age_minutes < 1:
            status.append("Image model: Training...")
        elif age_minutes < 5:
            status.append(f"Image model: Active (updated {int(age_minutes)}m ago)")
        else:
            status.append(f"Image model: Completed? (updated {format_time(image_model['age_seconds'])} ago)")
    
    if video_model:
        age_minutes = video_model['age_seconds'] / 60
        if age_minutes < 1:
            status.append("Video model: Training...")
        elif age_minutes < 5:
            status.append(f"Video model: Active (updated {int(age_minutes)}m ago)")
        else:
            status.append(f"Video model: Completed? (updated {format_time(video_model['age_seconds'])} ago)")
    elif image_model and image_model['age_seconds'] > 300:  # 5 minutes since image model updated
        status.append("Video model: Waiting to start...")
    else:
        status.append("Video model: Not started")
    
    return " | ".join(status)

def monitor():
    """Main monitoring loop"""
    print("=" * 80)
    print("🚀 LIVE TRAINING MONITOR")
    print("=" * 80)
    print("Press Ctrl+C to stop monitoring\n")
    
    last_clear = time.time()
    update_count = 0
    
    try:
        while True:
            # Clear screen every 10 updates for cleaner display
            if update_count % 10 == 0 and update_count > 0:
                os.system('cls' if os.name == 'nt' else 'clear')
                print("=" * 80)
                print("🚀 LIVE TRAINING MONITOR")
                print("=" * 80)
                print("Press Ctrl+C to stop monitoring\n")
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            # Get training processes
            training_procs = find_training_process()
            
            # Get model files
            models = get_model_files()
            
            # Print status
            print(f"\n[{timestamp}] Training Status Update")
            print("-" * 80)
            
            if training_procs:
                print(f"✅ Training Process(es) Running: {len(training_procs)}")
                for proc in training_procs:
                    try:
                        cpu = proc.get('cpu_percent', 0)
                        mem_info = proc.get('memory_info')
                        mem_mb = mem_info.rss / (1024 * 1024) if mem_info else 0
                        
                        create_time = proc.get('create_time', time.time())
                        runtime = time.time() - create_time
                        
                        status_icon = "🔥" if cpu > 5 else "⏸️"
                        print(f"  {status_icon} PID {proc['pid']}: CPU {cpu:.1f}% | Memory {mem_mb:.1f} MB | Runtime: {format_time(runtime)}")
                    except:
                        pass
            else:
                print("⚠️  No training processes detected")
            
            print("\n📊 Model Files:")
            if models:
                for model in models[:3]:  # Show top 3 most recent
                    age_str = format_time(model['age_seconds'])
                    status = "✅ Active" if model['age_seconds'] < 60 else "⏸️ Idle" if model['age_seconds'] < 300 else "✅ Complete"
                    print(f"  {status} {model['name']}: {format_size(model['size_mb'])} | Updated {age_str} ago")
            else:
                print("  ⏳ No model files yet (training just started)")
            
            print(f"\n📈 Progress: {estimate_progress(models)}")
            
            # Check for completion
            if not training_procs and models:
                all_old = all(m['age_seconds'] > 600 for m in models)  # 10 minutes old
                if all_old:
                    print("\n🎉 Training appears to be completed!")
                    print("   Check your terminal for final accuracy results.")
            
            print("\n" + "-" * 80)
            
            update_count += 1
            time.sleep(5)  # Update every 5 seconds
            
    except KeyboardInterrupt:
        print("\n\n✅ Monitoring stopped.")
        print("   Training continues in background.")
        print("   Check your terminal for detailed progress.")

if __name__ == '__main__':
    try:
        import psutil
    except ImportError:
        print("❌ Error: psutil not installed")
        print("   Install with: pip install psutil")
        sys.exit(1)
    
    monitor()

