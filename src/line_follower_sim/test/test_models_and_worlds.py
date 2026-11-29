import os
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from line_follower_sim.benchmark_suite import generate_report


def test_all_worlds_sdfs_and_urdfs_parse_cleanly():
    pkg_share = get_package_share_directory('line_follower_sim')

    expected_worlds = [f'track{i}' for i in range(1, 10)]
    world_files = sorted(os.listdir(os.path.join(pkg_share, 'worlds')))
    for prefix in expected_worlds:
        matches = [w for w in world_files if w.startswith(prefix + '_') and w.endswith('.world')]
        assert matches, f'Missing world file for {prefix}'
        tree = ET.parse(os.path.join(pkg_share, 'worlds', matches[0]))
        assert tree.getroot().tag == 'sdf'

    for model_name in ('custom_linefollower', 'turtlebot3_burger_linefollower', 'turtlebot3_waffle_pi_linefollower'):
        sdf_path = os.path.join(pkg_share, 'models', model_name, 'model.sdf')
        assert os.path.isfile(sdf_path)
        root = ET.parse(sdf_path).getroot()
        assert root.tag == 'sdf'

    custom_sdf = ET.parse(os.path.join(pkg_share, 'models', 'custom_linefollower', 'model.sdf')).getroot()
    sensor_names = {elem.attrib.get('name') for elem in custom_sdf.findall('.//sensor')}
    assert {'hls_lfcd_lds', 'camera', 'ir_bar_sensor'}.issubset(sensor_names)

    for urdf_name in ('custom_linefollower.urdf', 'turtlebot3_burger_tilted.urdf', 'turtlebot3_waffle_pi_tilted.urdf'):
        urdf_path = os.path.join(pkg_share, 'urdf', urdf_name)
        assert os.path.isfile(urdf_path)
        assert ET.parse(urdf_path).getroot().tag == 'robot'


def test_benchmark_suite_multi_metric_report_generation():
    rows = [
        {
            'track': 'track9', 'controller': 'stanley', 'status': 'PASS', 'laps': 1,
            'duration_sec': '64.20', 'distance_m': '10.90', 'avg_speed_mps': '0.170',
            'rmse_error': '0.0480', 'mae_error': '0.0360', 'max_error': '0.1120',
            'detected_pct': '98.5', 'intersection_locks': 0, 'coasts': 1,
            'searches': 0, 'avoidances': 1, 'station_stops': 0, 'yields': 1,
            'csv_file': 'dummy_stanley.csv',
        },
        {
            'track': 'track9', 'controller': 'ir_pid', 'status': 'PASS', 'laps': 1,
            'duration_sec': '52.10', 'distance_m': '11.20', 'avg_speed_mps': '0.205',
            'rmse_error': '0.1050', 'mae_error': '0.0880', 'max_error': '0.1700',
            'detected_pct': '97.0', 'intersection_locks': 0, 'coasts': 1,
            'searches': 0, 'avoidances': 1, 'station_stops': 0, 'yields': 1,
            'csv_file': 'dummy_ir.csv',
        },
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_p, md_p, png_p = generate_report(rows, tmpdir, make_plots=True)
        assert os.path.isfile(csv_p)
        assert os.path.isfile(md_p)
        assert png_p is not None and os.path.isfile(png_p)
