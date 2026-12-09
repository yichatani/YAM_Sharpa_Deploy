```bash
sudo ip link set can0 up type can bitrate 1000000
```







```bash
for id in {1..6}; do
    echo "Checking motor $id"
    python i2rt/motor_config_tool/dm_motor_registers.py \
        read Gr --motor-id "$id" --channel can0
done
```





```bash
python i2rt/robots/motor_chain_robot.py \
    --arm yam \
    --gripper no_gripper \
    --channel can0 \
    --operation-mode gravity_comp \
    --control-mode pd
```

