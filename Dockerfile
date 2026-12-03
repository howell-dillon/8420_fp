# Start from a base image with Python already installed
FROM python:3.11-slim

# Create and switch to a working directory inside the image
WORKDIR /app

# Copy your dependency list first (this lets Docker cache this layer
# so rebuilds are faster when only your code changes, not your dependencies)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of your project code
COPY . .

# What runs when a container starts from this image
CMD ["python", "Final_Project.py"]
