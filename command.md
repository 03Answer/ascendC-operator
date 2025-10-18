```
python generate_and_write_multi.py --model deepseek-chat --language ascendc --strategy add_shot --categories all --concurrency 300

python generate_and_write_multi.py --model deepseek-chat --language ascendc --strategy add_shot --categories activation --concurrency 300

nohup python generate_and_write_multi.py --model deepseek-chat --language ascendc --strategy add_shot --categories activation --concurrency 300 > generate_activation.log 2>&1 &
```
运行
```
nohup python generate_and_write_multi.py --model deepseek-chat --language ascendc --strategy add_shot --categories activation --concurrency 300 --output 111> generate_activation.log 2>&1 &
```

测试：
```
nohup python evaluation.py --model deepseek-chat --language ascendc --strategy add_shot --categories activation > evaluation.log 2>&1 &
```

无并发：
```
python generate_and_write1.py --model deepseek-chat --language ascendc --strategy add_shot --categories activation --output 111
```