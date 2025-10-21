import subprocess

# The name of the file you want to run
# file_to_run = "./test_stablebaselines3.py"
file_to_run = "./inference.py"
input_file = "./file.txt"

# Clear the file content before starting
with open(input_file, "w") as f:
    pass

# Run the main script 100 times
for i in range(100):
    subprocess.run(["python", file_to_run, str(i)], check=True)

# Now, read the file and calculate the average
total_sum = 0
line_count = 0

try:
    with open(input_file, "r") as f:
        for line in f:
            try:
                total_sum += float(line.strip())
                line_count += 1
            except ValueError:
                continue

    if line_count > 0:
        average = total_sum / line_count
        print(f"\nTotal numbers read: {line_count}")
        print(f"The average of the numbers is: {average}")
        with open('./log.txt', "a") as f:
            f.write(f'{average}\n')
            
            
    else:
        print("\nNo numbers were found in the file.")

except FileNotFoundError:
    print(f"\nOutput file '{input_file}' was not found.")