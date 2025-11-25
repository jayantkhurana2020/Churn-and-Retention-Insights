# Stage 1: Use a slim and secure base image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Create a non-root user for security
RUN addgroup --system app && adduser --system --group app

# Copy only the requirements file to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Change ownership of the files to the non-root user
RUN chown -R app:app /app

# Switch to the non-root user
USER app

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
# This now correctly points to the 'app' object in the 'app.py' file inside the 'app' directory
CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000"]