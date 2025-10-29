from controllers import Robot
import cv2
import numpy as np

TIME_STEP = 32
SCAN_SPEED = 0.02
PAN_LIMITS = (-1.2, 1.2)
TILT_LIMITS = (-0.4, 0.2)
STOP_DISTANCE_M = 0.4
STOP_BOX_HEIGHT = 150

robot = Robot()
print("=== TIAGo Conveyor Tracking ===")

# --- Camera setup ---
astra_rgb = robot.getDevice("Astra rgb")
astra_depth = robot.getDevice("Astra depth")
astra_rgb.enable(TIME_STEP)
astra_depth.enable(TIME_STEP)

# --- Head setup ---
head_pan = robot.getDevice("head_1_joint")
head_tilt = robot.getDevice("head_2_joint")

pan_sensor = head_pan.getPositionSensor()
tilt_sensor = head_tilt.getPositionSensor()
pan_sensor.enable(TIME_STEP)
tilt_sensor.enable(TIME_STEP)

# --- Wheels ---
left_wheel = robot.getDevice("wheel_left_joint")
right_wheel = robot.getDevice("wheel_right_joint")
left_wheel.setPosition(float('inf'))
right_wheel.setPosition(float('inf'))
left_wheel.setVelocity(0)
right_wheel.setVelocity(0)

print("Motors and sensors initialized. Starting detection...")

pan_angle = 0.0
tilt_angle = 0.0
scan_dir = 1

while robot.step(TIME_STEP) != -1:
    img = astra_rgb.getImage()
    depth_img = astra_depth.getRangeImage()
    
    if img:
        width = astra_rgb.getWidth()
        height = astra_rgb.getHeight()
        np_img = np.frombuffer(img, np.uint8).reshape((height, width, 4))
        np_img = cv2.cvtColor(np_img, cv2.COLOR_BGRA2BGR)
        
        hsv = cv2.cvtColor(np_img, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 500:
                x, y, w, h = cv2.boundingRect(largest)
                cx, cy = x + w//2, y + h//2
                cv2.rectangle(np_img, (x, y), (x+w, y+h), (0, 255, 255), 2)
                
                # Centering logic
                error_x = cx - width // 2
                current_pan = pan_sensor.getValue()
                pan_angle = np.clip(current_pan - error_x * 0.0005, *PAN_LIMITS)
                head_pan.setPosition(pan_angle)
                
                # Depth estimation
                try:
                    depth_array = np.array(depth_img).reshape((height, width))
                    region = depth_array[y:y+h, x:x+w]
                    region_valid = region[(region > 0) & (region < 10)]
                    if region_valid.size > 0:
                        avg_distance = np.median(region_valid)
                        cv2.putText(np_img, f"{avg_distance:.2f} m", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
                except Exception:
                    pass
        else:
            # Scan behavior
            pan_angle += SCAN_SPEED * scan_dir
            if pan_angle > PAN_LIMITS[1] or pan_angle < PAN_LIMITS[0]:
                scan_dir *= -1
                pan_angle = np.clip(pan_angle, *PAN_LIMITS)
            head_pan.setPosition(pan_angle)
    
        cv2.imshow("TIAGo Conveyor Feed", np_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()
