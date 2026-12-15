/* Loader checks on the real models/cnn_scratch.tq (path in argv[1]). */

#include <string.h>

#include "tq/crc32.h"
#include "tq/tinyq.h"
#include "tq_check.h"

static void restamp_crc(uint8_t *data, size_t size)
{
    const uint32_t crc = tq_crc32(data, size - 4);
    for (int i = 0; i < 4; ++i) {
        data[size - 4 + (size_t)i] = (uint8_t)(crc >> (8 * i));
    }
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        printf("usage: test_model <model.tq>\n");
        return 2;
    }
    uint8_t *data = NULL;
    size_t size = 0;
    TQ_CHECK_EQ_INT("lecture du modele", tq_read_file(argv[1], &data, &size), TQ_OK);
    if (data == NULL) {
        return tq_check_report("test_model");
    }

    static tq_model model;
    TQ_CHECK_EQ_INT("parse", tq_model_parse(data, size, &model), TQ_OK);
    TQ_CHECK_EQ_INT("nombre d'ops", model.n_ops, 22);
    TQ_CHECK_EQ_INT("classes", model.n_classes, 10);

    /* Sequence: LUT, then 4 x (conv, relu, conv, pool, relu|gap), then linear. */
    const tq_op_type block[5] = {TQ_OP_CONV3X3, TQ_OP_RELU_REQUANT, TQ_OP_CONV3X3, TQ_OP_MAXPOOL2X2,
                                 TQ_OP_RELU_REQUANT};
    TQ_CHECK_EQ_INT("op 0", model.ops[0].type, TQ_OP_INPUT_LUT);
    for (int b = 0; b < 4; ++b) {
        for (int k = 0; k < 5; ++k) {
            const tq_op_type want = (b == 3 && k == 4) ? TQ_OP_RELU_GAP_REQUANT : block[k];
            TQ_CHECK_EQ_INT("type d'op", model.ops[1 + 5 * b + k].type, want);
        }
    }
    TQ_CHECK_EQ_INT("op 21", model.ops[21].type, TQ_OP_LINEAR);

    /* First conv 64x64x3 -> 32 channels; last conv 8x8x256 -> 256. */
    TQ_CHECK_EQ_INT("conv1 Cin", model.ops[1].in_c, 3);
    TQ_CHECK_EQ_INT("conv1 Cout", model.ops[1].out_c, 32);
    TQ_CHECK_EQ_INT("conv8 H", model.ops[18].in_h, 8);
    TQ_CHECK_EQ_INT("conv8 Cout", model.ops[18].out_c, 256);

    /* Largest activation: 64 x 64 x 32 = 131,072 bytes; arena = 2 x 131,072 = 262,144. */
    TQ_CHECK_EQ_INT("plus grande activation", tq_max_activation_bytes(&model), 131072);
#ifdef TQ_KERNELS_NEON
    /* Plus the re-laid-out weights of the 8 convs. One block of 16 output
     * channels = 512 header bytes + Kp x 16, Kp = 9 x Cin rounded up to 16:
     *   Cin   3: Kp   32,  1,024 B x  2 blocks =   2,048
     *   Cin  32: Kp  288,  5,120 B x 2 + x 4  =  30,720
     *   Cin  64: Kp  576,  9,728 B x 4 + x 8  = 116,736
     *   Cin 128: Kp 1152, 18,944 B x 8 + x 16 = 454,656
     *   Cin 256: Kp 2304, 37,376 B x 16       = 598,016
     * total 1,202,176. Plus one 256-byte table per ReLU-requant op (7 of
     * them): 1,792. Plus the conv scratch: the implicit-GEMM convs need one
     * padding row of Cin bytes (at most 256), the first conv (Cin = 3) four
     * im2col rows of 32 bytes (128), so 256, once per possible thread (4):
     * 1,024.
     * 262,144 + 1,202,176 + 1,792 + 1,024 = 1,467,136. */
    TQ_CHECK_EQ_INT("taille arene (neon)", tq_arena_bytes(&model), 1467136);
#else
    TQ_CHECK_EQ_INT("taille arene", tq_arena_bytes(&model), 262144);
#endif

    tq_engine engine;
    static _Alignas(16) uint8_t small_arena[1024];
    TQ_CHECK_EQ_INT("arene trop petite", tq_engine_init(&engine, &model, small_arena, sizeof small_arena),
                    TQ_ERR_ARENA);

    /* Corruption: one flipped bit anywhere -> CRC error. */
    data[size / 2] ^= 0x01;
    TQ_CHECK_EQ_INT("bit inverse", tq_model_parse(data, size, &model), TQ_ERR_CRC);
    data[size / 2] ^= 0x01;

    /* Wrong magic with a valid CRC must be caught by the magic check. */
    data[0] = 'X';
    restamp_crc(data, size);
    TQ_CHECK_EQ_INT("mauvais magic", tq_model_parse(data, size, &model), TQ_ERR_MAGIC);
    data[0] = 'T';

    /* Unknown version. */
    data[4] = 2;
    restamp_crc(data, size);
    TQ_CHECK_EQ_INT("mauvaise version", tq_model_parse(data, size, &model), TQ_ERR_VERSION);
    data[4] = 1;

    /* A shift of 0 in the first RELU_REQUANT (op 2) is outside [1, 62]: format error.
     * Op entries start at byte 24, 48 bytes each; shift is at +18 in the entry. */
    const size_t shift_at = 24 + 2 * 48 + 18;
    const uint8_t saved = data[shift_at];
    data[shift_at] = 0;
    restamp_crc(data, size);
    TQ_CHECK_EQ_INT("shift hors limites", tq_model_parse(data, size, &model), TQ_ERR_FORMAT);
    data[shift_at] = saved;

    /* Broken chain: op 3 (conv) claims 33 input channels instead of 32. in_c is at +6. */
    const size_t cin_at = 24 + 3 * 48 + 6;
    data[cin_at] = 33;
    restamp_crc(data, size);
    TQ_CHECK_EQ_INT("chaine de formes", tq_model_parse(data, size, &model), TQ_ERR_FORMAT);
    data[cin_at] = 32;

    restamp_crc(data, size);
    TQ_CHECK_EQ_INT("restaure", tq_model_parse(data, size, &model), TQ_OK);
    TQ_CHECK_EQ_INT("tronque", tq_model_parse(data, size - 100, &model), TQ_ERR_CRC);
    TQ_CHECK_EQ_INT("trop court", tq_model_parse(data, 10, &model), TQ_ERR_TRUNCATED);
    TQ_CHECK_EQ_INT("non aligne", tq_model_parse(data + 1, size - 1, &model), TQ_ERR_ARG);

    tq_free_aligned(data);
    return tq_check_report("test_model");
}
