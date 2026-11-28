"""Official replay URL resolution and per-user playback authentication."""

import base64
import json
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse
from unittest.mock import Mock, patch

import requests
from click.testing import CliRunner

from main import cli
from src.auth import GET_SUB_INFO_API
from src.crawler import CatalogueAuthError, Lesson, _sign_replay_url, resolve_replay_url


TOKEN = "header." + base64.urlsafe_b64encode(
    b'{"sub":123,"tenant_id":112}'
).decode().rstrip("=") + ".signature"
OLD_URL = "https://resource.cmc.zju.edu.cn/play/2/pdefault/sample.mp4"
CDN_URL = "https://vod.cmc.zju.edu.cn/pdefault/sample.mp4?auth_key=cdn-signature"
LESSON = Lesson("1996098", "Recording", OLD_URL)


def response(body, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(body).encode()
    return result


class PlaybackAuthTests(unittest.TestCase):
    def test_official_signature_preserves_cdn_auth_and_replaces_old_t(self):
        with patch("src.crawler.time.time", return_value=1795898690):
            signed = _sign_replay_url(CDN_URL + "&t=stale&empty=", TOKEN)
        parsed = urlparse(signed)
        query = parse_qs(parsed.query, keep_blank_values=True)
        self.assertEqual(query, {
            "auth_key": ["cdn-signature"], "empty": [""],
            "t": ["123-1795898690-8ea2d60eaf848e3331e44f92f5194b26"],
        })
        self.assertEqual(parsed.path, "/pdefault/sample.mp4")

    def test_invalid_identity_requires_authentication(self):
        for token in ("", "not-a-jwt", "header.e30.signature"):
            with self.subTest(token=token), self.assertRaises(CatalogueAuthError):
                _sign_replay_url(CDN_URL, token)

    def resolve(self, detail, status=200, **extra):
        session = requests.Session()
        session.headers["Authorization"] = "Bearer " + TOKEN
        session.get = Mock(return_value=response({"code": 0, "data": detail, **extra}, status))
        result = resolve_replay_url(session, "86161", LESSON)
        session.get.assert_called_once_with(
            GET_SUB_INFO_API, params={"course_id": "86161", "sub_id": "1996098"}, timeout=15,
        )
        return result

    def test_teacher_preview_is_preferred_to_ppt_and_student_streams(self):
        url = self.resolve({
            "video_list": {
                "0": {"type": "2", "preview_url": "https://media.example/ppt.mp4"},
                "1": {"type": "3", "preview_url": CDN_URL},
            },
            "playurl": {"0": "https://media.example/student.mp4"},
        })
        self.assertEqual(urlparse(url).hostname, "vod.cmc.zju.edu.cn")
        self.assertIn("t", parse_qs(urlparse(url).query))

    def test_playurl_variants_are_signed(self):
        for playback in ({"0": CDN_URL}, [CDN_URL], CDN_URL):
            with self.subTest(playback=playback):
                url = self.resolve({"playurl": playback})
                self.assertEqual(parse_qs(urlparse(url).query)["auth_key"], ["cdn-signature"])
                self.assertIn("t", parse_qs(urlparse(url).query))

    def test_old_url_remains_available_if_details_have_no_playback(self):
        self.assertEqual(self.resolve({"playurl": {"0": ""}, "video_list": []}), OLD_URL)

    def test_playback_detail_auth_failures_enter_login_retry(self):
        for status, extra in (
            (401, {}), (403, {}), (200, {"code": 500, "msg": "用户认证失败"}),
        ):
            with self.subTest(status=status, extra=extra), self.assertRaises(CatalogueAuthError):
                self.resolve({}, status, **extra)

    def test_other_api_errors_do_not_use_stale_catalogue_url(self):
        with self.assertRaisesRegex(RuntimeError, "Failed to fetch replay details"):
            self.resolve({}, code=500, msg="service error")

    def test_cli_downloads_signed_url_and_reuses_refreshed_identity(self):
        session = requests.Session()
        session.get = Mock(side_effect=[
            response({}, 403), response({}, 403), response({"code": 0, "data": {"playurl": {"0": CDN_URL}}}),
        ])
        authenticated = requests.Session()
        authenticated.get = Mock(return_value=response({"success": True, "result": {"data": [{
            "sub_id": LESSON.sub_id, "title": LESSON.title, "content": json.dumps({"url": OLD_URL}),
        }]}}))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {
                "ZJU_TOKEN": "expired", "ZJU_USERNAME": "student", "ZJU_PASSWORD": "password",
            }, clear=True),
            patch("main._get_session", return_value=session),
            patch("src.auth.refresh_token", return_value=(authenticated, TOKEN)) as refresh,
            patch("src.crawler.download_audio", return_value="audio.wav") as download,
            patch("src.transcriber.transcribe_local", return_value=[]),
        ):
            result = CliRunner().invoke(cli, [
                "transcribe", "https://classroom.zju.edu.cn/livingroom?course_id=86161&sub_id=1996098",
                "--batch-size", "8", "-o", tmp,
            ])
        self.assertEqual(result.exit_code, 0, result.output)
        refresh.assert_called_once()
        self.assertEqual(session.headers["Authorization"], "Bearer " + TOKEN)
        download.assert_called_once()
        query = parse_qs(urlparse(download.call_args.kwargs["video_url"]).query)
        self.assertEqual(query["auth_key"], ["cdn-signature"])
        self.assertEqual(query["t"][0].split("-")[0], "123")
        self.assertNotIn(TOKEN, result.output)


if __name__ == "__main__":
    unittest.main()
