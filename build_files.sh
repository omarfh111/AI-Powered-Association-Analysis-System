# build_files.sh
pip install -r requirements.txt
python3.12 BI/manage.py collectstatic --noinput
