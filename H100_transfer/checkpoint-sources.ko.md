# GR00T와 Xiaomi 체크포인트

이번 실험의 GR00T 버전은 사용자가 선택한 N1.6이다. RoboCasa는 PandaOmron이 주방에서 수행하는 24개 atomic task를 뜻한다. Xiaomi와 NVIDIA의 공식 평가 코드·표에서 24개 환경 이름이 일치하는지 검사했다. [태스크 목록과 출처](robocasa24.json)

| 모델과 용도 | 사용 가중치 | 확인 사항 |
|---|---|---|
| GR00T N1.6, LIBERO | [0xAnkitSingh/GR00T-N1.6-LIBERO](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO/tree/d690a226ad06e81736786f56cf879d2ed1dd3f0f) | 커뮤니티 LIBERO 파인튜닝. 두 suite에 같은 가중치를 쓴다. N1.6 기본 모델의 배포 파일에는 LIBERO 정규화 통계와 processor modality 설정이 빠져 있다. |
| GR00T N1.6, RoboCasa Kitchen | [nvidia/GR00T-N1.6-3B](https://huggingface.co/nvidia/GR00T-N1.6-3B/tree/d0814e7ecb19202e7c8468b46098b0b7ef3a6d61) | NVIDIA가 공식 24-task Kitchen 평가에 지정한 모델. 발행자가 보고한 평균은 66.22%. 두 가중치 shard의 크기와 SHA-256을 원격 LFS 메타데이터와 대조했다. [공식 평가](https://github.com/NVIDIA/Isaac-GR00T/blob/n1d6/examples/robocasa/README.md) · [검증값](groot16-robocasa/checkpoint-verification.json) |
| Xiaomi-Robotics-1, RoboCasa Kitchen | [XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa) | Xiaomi 전용 가중치와 입출력 processor. upstream 평가 예제는 Kitchen v0.2, 24개 × 100회에서 74.2%를 보고한다. [공식 평가](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/eval_robocasa/README.md) · [가중치 검증값](xiaomi/checkpoint-verification.txt) |

## 다른 GR00T 버전의 배포 상태

- N1.5의 공개 Kitchen 체크포인트는 `prehj/GR00T-N1.5-robocasa-baseline`이다. 커뮤니티가 60,000-step fine-tune, 24태스크 × 50회, 4 denoising steps에서 65.7%를 보고했다. 이 모델 카드에서 safetensors, 정규화 통계와 `new_embodiment` 태그를 확인했다. [모델 카드](https://huggingface.co/prehj/GR00T-N1.5-robocasa-baseline/tree/b10b20b7673bd9c713dc4f72be2b97731bade32b)
- N1.7의 공식 checkpoint 표에는 기본 `3B`, `LIBERO`, `DROID`, `SimplerEnv-Bridge`, `SimplerEnv-Fractal`이 있다. LIBERO는 Spatial, Object, Goal, LIBERO-10의 하위 디렉터리를 제공한다. RoboLab 문서는 DROID 모델을 사용한다. [공식 배포 목록](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90) · [LIBERO 가중치](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO/tree/main)
- N1.7 Kitchen의 70.8%는 NVIDIA가 fine-tune한 모델의 공식 보고값이다. 공식 문서에서 그 체크포인트의 다운로드 링크를 찾지 못했다. 공개 BC2 체크포인트는 PandaOmron Kitchen 중 네 태스크를 학습했고, 공개 GR1 Tabletop 60k는 다른 로봇·다른 24태스크를 학습했다. [공식 Kitchen 표](https://github.com/NVIDIA/Isaac-GR00T/blob/708617f5716c63fc0a327391492ea2b91977ae90/examples/robocasa/README.md) · [BC2](https://huggingface.co/RLobot-jun/gr00t-n1.7-robocasa-bc2-30k) · [GR1 Tabletop](https://huggingface.co/nvkartik/GR00T-N1.7-3B-RoboCasa-GR1-Tabletop-60k)
