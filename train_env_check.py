from torchvision import models


def check_model(name, builder):
    try:
        _ = builder(weights=None)
        print(f"{name}: OK")
    except Exception as exc:
        print(f"{name}: FAIL -> {exc}")


def main():
    check_model("resnet18", models.resnet18)
    check_model("mobilenet_v3_small", models.mobilenet_v3_small)
    check_model("efficientnet_b0", models.efficientnet_b0)


if __name__ == "__main__":
    main()
