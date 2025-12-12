"""
Simple Live Training Monitor (No external dependencies)
Shows basic training status updates
"""

import os
import time
from pathlib import Path
from datetime import datetime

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

def monitor():
    """Main monitoring loop"""
    print("=" * 80)
    print("🚀 LIVE TRAINING MONITOR (Simple)")
    print("=" * 80)
    print("Press Ctrl+C to stop monitoring\n")
    
    update_count = 0
    last_model_state = None
    
    try:
        while True:
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            # Get model files
            models = get_model_files()
            
            # Detect changes
            current_state = tuple((m['name'], m['modified'].timestamp()) for m in models)
            has_changes = current_state != last_model_state
            last_model_state = current_state
            
            # Print status
            print(f"\n[{timestamp}] Status Update #{update_count + 1}")
            print("-" * 80)
            
            print("\n📊 Model Files:")
            if models:
                for model in models[:3]:  # Show top 3 most recent
                    age_str = format_time(model['age_seconds'])
                    if model['age_seconds'] < 60:
                        status = "🔥 ACTIVE - Training in progress!"
                    elif model['age_seconds'] < 300:
                        status = "⏸️  Idle (may be between epochs)"
                    else:
                        status = "✅ Complete"
                    
                    change_indicator = " 🆕 NEW!" if has_changes and model['age_seconds'] < 10 else ""
                    print(f"  {status} {model['name']}{change_indicator}")
                    print(f"     Size: {format_size(model['size_mb'])} | Last updated: {age_str} ago")
                    print(f"     Modified: {model['modified'].strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                print("  ⏳ No model files yet")
                print("     Training is starting up...")
            
            # Progress estimation
            print("\n📈 Training Progress:")
            if not models:
                print("  Phase: Initialization (loading dataset...)")
            else:
                image_model = next((m for m in models if 'image' in m['name'].lower()), None)
                video_model = next((m for m in models if 'video' in m['name'].lower() and 'face' in m['name'].lower()), None)
                
                if image_model:
                    age_min = image_model['age_seconds'] / 60
                    if age_min < 1:
                        print("  Phase: Image Model - Active Training 🔥")
                    elif age_min < 5:
                        print(f"  Phase: Image Model - Recent activity ({int(age_min)}m ago)")
                    else:
                        print(f"  Phase: Image Model - Completed or paused")
                
                if video_model:
                    age_min = video_model['age_seconds'] / 60
                    if age_min < 1:
                        print("  Phase: Video Model - Active Training 🔥")
                    elif age_min < 5:
                        print(f"  Phase: Video Model - Recent activity ({int(age_min)}m ago)")
                    else:
                        print(f"  Phase: Video Model - Completed or paused")
                elif image_model and image_model['age_seconds'] > 300:
                    print("  Phase: Waiting for Video Model to start...")
            
            print("\n" + "-" * 80)
            print("💡 Tip: Check your terminal window for detailed epoch-by-epoch progress")
            print("   Look for messages like: 'Epoch [X/60] | Train: acc=0.XX'")
            
            update_count += 1
            time.sleep(10)  # Update every 10 seconds
            
    except KeyboardInterrupt:
        print("\n\n✅ Monitoring stopped.")
        print("   Training continues in background.")
        print("   Run this script again anytime to check status.")

if __name__ == '__main__':
    monitor()

