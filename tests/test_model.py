"""Check CTC likelihoods, temporal padding, and recognizer weight reloads."""

import io
import math
import unittest

import torch
from torch import nn

from evenki import BLANK_ID, PHONE_TO_ID, SYMBOLS, model
from evenki.audio import MEL_BANDS
from evenki.xlsr import XLSR_WIDTH, align_to_ctc_grid


CLASSES = len(SYMBOLS) + 1
A = PHONE_TO_ID["a"]
AFFRICATE = PHONE_TO_ID["tS"]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(398)

    def test_linear_head_shapes_and_frame_independence(self):
        recognizer = model.LinearCTC()
        features = torch.randn(2, 3, MEL_BANDS)
        lengths = torch.tensor([3, 2])
        logits = recognizer(features, lengths)
        self.assertEqual(tuple(logits.shape), (2, 3, CLASSES))
        self.assertEqual(sum(parameter.numel() for parameter in recognizer.parameters()), 1_722)
        self.assertEqual(torch.count_nonzero(logits[1, 2:]).item(), 0)

        changed = features.clone()
        changed[0, 1] += 2
        updated = recognizer(changed, lengths)
        torch.testing.assert_close(updated[0, [0, 2]], logits[0, [0, 2]], atol=0, rtol=0)
        torch.testing.assert_close(updated[1], logits[1], atol=0, rtol=0)
        self.assertFalse(torch.equal(updated[0, 1], logits[0, 1]))

    def test_linear_ctc_matches_hand_enumerated_alignments(self):
        recognizer = model.LinearCTC().double()
        with torch.no_grad():
            for parameter in recognizer.parameters():
                parameter.zero_()
        features = torch.randn(1, 2, MEL_BANDS, dtype=torch.float64)
        lengths = torch.tensor([2])
        logits = recognizer(features, lengths)
        result = model.ctc_loss(logits, lengths, torch.tensor([A]), torch.tensor([1]))

        # With uniform probabilities, [a,a], [a,blank], [blank,a] each have
        # probability 1/42**2 and are the only alignments of the one-phone target.
        self.assertAlmostEqual(result.loss.item(), -math.log(3 / CLASSES ** 2), places=10)
        self.assertEqual(result.feasible_count, 1)
        self.assertEqual(result.infeasible_indices, ())
        result.loss.backward()
        for parameter in recognizer.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_repeated_targets_need_an_intervening_blank(self):
        logits = torch.zeros(3, 4, CLASSES, dtype=torch.float64, requires_grad=True)
        lengths = torch.tensor([2, 3, 1])
        targets = torch.tensor([A, A, A, A])
        result = model.ctc_loss(logits, lengths, targets, torch.tensor([2, 2, 0]))

        # Two frames cannot produce [a,a]. The three-frame version has one
        # alignment [a,blank,a]. The empty target requires a blank on its one frame.
        expected = (3 * math.log(CLASSES) / 2 + math.log(CLASSES)) / 2
        self.assertAlmostEqual(result.loss.item(), expected, places=10)
        self.assertEqual(result.feasible_count, 2)
        self.assertEqual(result.infeasible_indices, (0,))
        result.loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(torch.count_nonzero(logits.grad[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(logits.grad[1, 3:]).item(), 0)
        self.assertEqual(torch.count_nonzero(logits.grad[2, 1:]).item(), 0)
        self.assertNotEqual(torch.count_nonzero(logits.grad[1, :3]).item(), 0)

    def test_all_infeasible_batch_has_no_loss(self):
        logits = torch.zeros(1, 2, CLASSES, requires_grad=True)
        result = model.ctc_loss(logits, torch.tensor([2]), torch.tensor([A, A]), torch.tensor([2]))
        self.assertIsNone(result.loss)
        self.assertEqual(result.feasible_count, 0)
        self.assertEqual(result.infeasible_indices, (0,))

    def test_ctc_rejects_invalid_lengths_and_blank_targets(self):
        logits = torch.zeros(1, 2, CLASSES)
        for frame_lengths, targets, target_lengths in (
            ([3], [A], [1]),
            ([2], [A], [2]),
            ([2], [BLANK_ID], [1]),
        ):
            with self.subTest(
                frame_lengths=frame_lengths, targets=targets, target_lengths=target_lengths,
            ):
                with self.assertRaises(ValueError):
                    model.ctc_loss(
                        logits, torch.tensor(frame_lengths), torch.tensor(targets),
                        torch.tensor(target_lengths),
                    )

    def test_cnn_has_the_planned_convolutions(self):
        recognizer = model.TemporalCNN()
        convolutions = [layer for layer in recognizer.modules() if isinstance(layer, nn.Conv1d)]
        widths = [layer.kernel_size[0] for layer in convolutions]
        dilations = [layer.dilation[0] for layer in convolutions]
        self.assertEqual(widths, [5, 3, 3, 3, 3, 3, 3, 1])
        self.assertEqual(dilations, [1, 1, 1, 2, 2, 4, 4, 1])
        self.assertTrue(all(layer.stride == (1,) for layer in convolutions))
        self.assertEqual(1 + sum((width - 1) * dilation
                                 for width, dilation in zip(widths, dilations)), 33)
        parameters = sum(parameter.numel() for parameter in recognizer.parameters())
        self.assertEqual(parameters, 1_243_434)

    def test_cnn_valid_logits_match_singletons_with_nonzero_padding(self):
        recognizer = model.TemporalCNN().eval()
        lengths = torch.tensor([1, 7, 41])
        features = torch.randn(3, 41, MEL_BANDS)
        with torch.no_grad():
            mixed = recognizer(features, lengths)
            self.assertEqual(tuple(mixed.shape), (3, 41, CLASSES))
            for row, length in enumerate(lengths.tolist()):
                with self.subTest(length=length):
                    unpadded = features[row:row + 1, :length]
                    single = recognizer(unpadded, lengths[row:row + 1])
                    torch.testing.assert_close(
                        mixed[row, :length], single[0], atol=2e-6, rtol=1e-5,
                    )
                    self.assertEqual(torch.count_nonzero(mixed[row, length:]).item(), 0)

    def test_cnn_ctc_backpropagation_has_finite_gradients(self):
        recognizer = model.TemporalCNN()
        lengths = torch.tensor([9, 5])
        logits = recognizer(torch.randn(2, 9, MEL_BANDS), lengths)
        result = model.ctc_loss(
            logits, lengths, torch.tensor([A, A, AFFRICATE, A]), torch.tensor([2, 2]),
        )
        self.assertEqual(result.feasible_count, 2)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for parameter in recognizer.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_xlsr_alignment_handles_both_endpoint_cases(self):
        native = torch.tensor([[0.0], [2.0], [8.0]])
        for length, values in ((5, [0, 1, 2, 5, 8]), (6, [0, 1, 2, 5, 8, 8])):
            with self.subTest(ctc_frames=length):
                expected = torch.tensor(values, dtype=torch.float32).unsqueeze(1)
                torch.testing.assert_close(align_to_ctc_grid(native, length), expected)
        torch.testing.assert_close(align_to_ctc_grid(native[:1], 2), torch.zeros(2, 1))

    def test_xlsr_cnn_matches_seed_and_ignores_native_padding(self):
        cnn = model.TemporalCNN()
        torch.manual_seed(398)
        recognizer = model.XLSRCTC()
        for mel_parameter, xlsr_parameter in zip(cnn.parameters(), recognizer.cnn.parameters()):
            torch.testing.assert_close(mel_parameter, xlsr_parameter, atol=0, rtol=0)

        features = torch.randn(2, 5, XLSR_WIDTH)
        features[1, 2:] += 100.0
        lengths = torch.tensor([9, 4])
        logits = recognizer(features, lengths)
        self.assertEqual(logits.shape, (2, 9, CLASSES))
        with torch.no_grad():
            short_logits = recognizer(features[1:2, :2], lengths[1:2])
            torch.testing.assert_close(logits[1, :4], short_logits[0], atol=1e-6, rtol=1e-5)
            self.assertEqual(torch.count_nonzero(logits[1, 4:]).item(), 0)

        result = model.ctc_loss(
            logits, lengths, torch.tensor([A, A, AFFRICATE, A]), torch.tensor([2, 2]),
        )
        self.assertEqual(result.feasible_count, 2)
        result.loss.backward()
        self.assertTrue(torch.isfinite(recognizer.projection.weight.grad).all())
        self.assertGreater(torch.count_nonzero(recognizer.projection.weight.grad).item(), 0)

    def test_both_heads_reload_from_serialized_model_checkpoints(self):
        features = torch.randn(2, 8, MEL_BANDS)
        lengths = torch.tensor([8, 3])
        for architecture, model_type in (("linear", model.LinearCTC), ("cnn", model.TemporalCNN)):
            with self.subTest(architecture=architecture):
                recognizer = model_type()
                checkpoint = model.model_checkpoint(recognizer)
                self.assertEqual(checkpoint["architecture"], architecture)
                self.assertEqual(checkpoint["blank_id"], BLANK_ID)
                self.assertEqual(tuple(checkpoint["symbols"]), SYMBOLS)
                with torch.no_grad():
                    expected = recognizer(features, lengths)
                    # An optimizer update after capture must leave the saved epoch intact.
                    next(recognizer.parameters()).add_(0.5)
                with io.BytesIO() as stream:
                    torch.save(checkpoint, stream)
                    stream.seek(0)
                    persisted = torch.load(stream, map_location="cpu", weights_only=True)
                reloaded = model.model_from_checkpoint(persisted)
                self.assertIsNot(recognizer, reloaded)
                with torch.no_grad():
                    torch.testing.assert_close(
                        reloaded(features, lengths), expected, atol=0, rtol=0,
                    )

    def test_reload_rejects_mismatched_vocabulary(self):
        checkpoint = model.model_checkpoint(model.LinearCTC())
        for mismatch in ({"symbols": SYMBOLS[::-1]}, {"blank_id": A}):
            with self.subTest(mismatch=mismatch):
                with self.assertRaisesRegex(ValueError, "[Vv]ocabulary|[Bb]lank"):
                    model.model_from_checkpoint({**checkpoint, **mismatch})

    def test_reload_preserves_dtype_and_does_not_change_snapshot(self):
        original = model.LinearCTC().double()
        checkpoint = model.model_checkpoint(original)
        restored = model.model_from_checkpoint(checkpoint)
        with torch.no_grad():
            torch.testing.assert_close(restored.head.weight, original.head.weight, rtol=0, atol=0)
            restored.head.weight.add_(1)
        torch.testing.assert_close(checkpoint["state_dict"]["head.weight"], original.head.weight)


if __name__ == "__main__":
    unittest.main()
