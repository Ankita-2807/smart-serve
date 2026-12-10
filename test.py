from predict import predict

print("Normal Tuesday  :", predict("2026-07-07", 0, "None"))
print("Saturday        :", predict("2026-07-11", 0, "None"))
print("Festival Sunday :", predict("2026-07-12", 1, "Festival"))