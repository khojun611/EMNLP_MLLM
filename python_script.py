import os
import subprocess

# 설정
input_folder = "./datasets/totaltext/Images/Test"  # 입력 이미지 폴더 경로
output_folder = "totaltext/"  # 출력 폴더 경로
checkpoint = "pretrained_checkpoint/sam_tss_h_totaltext.pth"  # 체크포인트 경로
model_type = "vit_h"  # 모델 타입

# 입력 폴더의 모든 이미지 파일 가져오기
image_files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

# 각 이미지에 대해 명령 실행
for image_file in image_files:
    input_path = os.path.join(input_folder, image_file)
    command = [
        "python", "demo_hisam.py",
        "--checkpoint", checkpoint,
        "--model-type", model_type,
        "--input", input_path,
        "--output", output_folder
    ]
    print(f"Processing: {input_path}")
    subprocess.run(command)

print("All images processed!")
