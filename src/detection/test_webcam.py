"""
Webcam Test Script
Task 1.3 from Solo Roadmap

This script tests if your webcam is accessible and displays the video feed.
Press 'q' to quit.
"""

import cv2
import sys


def test_webcam():
    """Test webcam access and display video feed."""
    
    print("=" * 60)
    print("WEBCAM TEST")
    print("=" * 60)
    print("Attempting to access webcam (index 0)...")
    
    # Try to open webcam
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("\n❌ ERROR: Cannot access webcam!")
        print("\nPossible solutions:")
        print("1. Check if webcam is connected")
        print("2. Check if another application is using the webcam")
        print("3. Try a different camera index (1, 2, etc.)")
        print("4. Check webcam permissions in Windows settings")
        return False
    
    print("✅ Webcam opened successfully!")
    print("\nWebcam properties:")
    print(f"  - Width: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}")
    print(f"  - Height: {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"  - FPS: {int(cap.get(cv2.CAP_PROP_FPS))}")
    
    print("\n" + "=" * 60)
    print("Press 'q' to quit")
    print("=" * 60)
    
    frame_count = 0
    
    try:
        while True:
            # Read frame from webcam
            ret, frame = cap.read()
            
            if not ret:
                print("\n❌ ERROR: Failed to read frame from webcam")
                break
            
            frame_count += 1
            
            # Add text overlay
            cv2.putText(
                frame, 
                f'Frame: {frame_count}', 
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            
            cv2.putText(
                frame, 
                "Press 'q' to quit", 
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                (0, 255, 0), 
                2
            )
            
            # Display the frame
            cv2.imshow('Webcam Test', frame)
            
            # Check for 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n✅ Test completed successfully!")
                print(f"Total frames captured: {frame_count}")
                break
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
    
    finally:
        # Release webcam and close windows
        cap.release()
        cv2.destroyAllWindows()
        print("\nWebcam released and windows closed.")
    
    return True


if __name__ == "__main__":
    print("\n")
    success = test_webcam()
    
    if success:
        print("\n" + "=" * 60)
        print("✅ WEBCAM TEST PASSED")
        print("=" * 60)
        print("Your webcam is working correctly!")
        print("You can now proceed to Task 2.1 (Real-time face detection)")
        sys.exit(0)
    else:
        print("\n" + "=" * 60)
        print("❌ WEBCAM TEST FAILED")
        print("=" * 60)
        print("Please fix the webcam issue before continuing.")
        sys.exit(1)
